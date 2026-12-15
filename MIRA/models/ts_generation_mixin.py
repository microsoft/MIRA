# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import warnings
from typing import Any, Dict, List, Optional, Union

import torch

from transformers import GenerationMixin, LogitsProcessorList, StoppingCriteriaList
from transformers.generation import validate_stopping_criteria, EosTokenCriteria
from transformers.generation.utils import GenerateNonBeamOutput, GenerateEncoderDecoderOutput, GenerateDecoderOnlyOutput
from transformers.utils import ModelOutput

from .utils_time_normalization import compute_time_norm_stats


class MIRAGenerationMixin(GenerationMixin):

    def _greedy_search(
            self,
            input_ids: torch.Tensor,
            logits_processor: Optional[LogitsProcessorList] = None,
            stopping_criteria: Optional[StoppingCriteriaList] = None,
            max_length: Optional[int] = None,
            pad_token_id: Optional[int] = None,
            eos_token_id: Optional[Union[int, List[int]]] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            output_scores: Optional[bool] = None,
            output_logits: Optional[bool] = None,
            return_dict_in_generate: Optional[bool] = None,
            synced_gpus: bool = False,
            streamer: Optional["BaseStreamer"] = None,
            **model_kwargs,
    ) -> Union[GenerateNonBeamOutput, torch.Tensor]:
        input_ids_origin_device = input_ids.device
        input_ids = input_ids.to(self.device)
        
        if len(input_ids.shape) == 2:
            batch_size, cur_len = input_ids.shape
            input_ids = input_ids.unsqueeze(-1) 
        elif len(input_ids.shape) == 3:
            batch_size, cur_len, _ = input_ids.shape
        else:
            raise ValueError(f'Input shape must be [batch_size, seq_len] or [batch_size, seq_len, input_size], got {input_ids.shape}')
        
        logits_processor = logits_processor if logits_processor is not None else LogitsProcessorList()
        stopping_criteria = stopping_criteria if stopping_criteria is not None else StoppingCriteriaList()
        
        if max_length is not None:
            warnings.warn(
                "`max_length` is deprecated in this function, use"
                " `stopping_criteria=StoppingCriteriaList([MaxLengthCriteria(max_length=max_length)])` instead.",
                UserWarning,
            )
            stopping_criteria = validate_stopping_criteria(stopping_criteria, max_length)
        
        pad_token_id = pad_token_id if pad_token_id is not None else self.generation_config.pad_token_id
        
        if eos_token_id is not None:
            stopping_criteria.append(EosTokenCriteria(eos_token_id=eos_token_id))
        else:
            eos_token_id = [
                criteria.eos_token_id.tolist() for criteria in stopping_criteria if hasattr(criteria, "eos_token_id")
            ]
            eos_token_id = eos_token_id[0] if eos_token_id else None
            if eos_token_id is None and self.generation_config.eos_token_id is not None:
                eos_token_id = self.generation_config.eos_token_id
                stopping_criteria.append(EosTokenCriteria(eos_token_id=eos_token_id))

        if isinstance(eos_token_id, int):
            eos_token_id = [eos_token_id]
        
        output_scores = output_scores if output_scores is not None else self.generation_config.output_scores
        output_attentions = (
            output_attentions if output_attentions is not None else self.generation_config.output_attentions
        )
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.generation_config.output_hidden_states
        )
        return_dict_in_generate = (
            return_dict_in_generate
            if return_dict_in_generate is not None
            else self.generation_config.return_dict_in_generate
        )

        raw_logits = () if (return_dict_in_generate and output_logits) else None
        scores = () if (return_dict_in_generate and output_scores) else None
        decoder_attentions = () if (return_dict_in_generate and output_attentions) else None
        cross_attentions = () if (return_dict_in_generate and output_attentions) else None
        decoder_hidden_states = () if (return_dict_in_generate and output_hidden_states) else None

        if return_dict_in_generate and self.config.is_encoder_decoder:
            encoder_attentions = model_kwargs["encoder_outputs"].get("attentions") if output_attentions else None
            encoder_hidden_states = (
                model_kwargs["encoder_outputs"].get("hidden_states") if output_hidden_states else None
            )

        if "inputs_embeds" in model_kwargs:
            cur_len = model_kwargs["inputs_embeds"].shape[1]
        
        this_peer_finished = False
        unfinished_sequences = torch.ones(batch_size, dtype=torch.long, device=input_ids.device)
        model_kwargs["cache_position"] = torch.arange(cur_len, device=input_ids.device)

        max_length = stopping_criteria.max_length

        if "time_values" not in model_kwargs or model_kwargs["time_values"] is None:
            model_kwargs["time_values"] = torch.arange(
                cur_len, dtype=torch.float32, device=input_ids.device
            ).unsqueeze(0).expand(batch_size, -1).clone()
            warnings.warn("time_values not provided, using default sequential time [0, 1, 2, ...]")
        else:
            tv = model_kwargs["time_values"].to(device=input_ids.device)
            if tv.dim() == 1:
                tv = tv.unsqueeze(0).expand(batch_size, -1)
            elif tv.shape[0] == 1 and batch_size > 1:
                tv = tv.expand(batch_size, -1)
            model_kwargs["time_values"] = tv

        attn_mask = model_kwargs.get("attention_mask", None)
        if attn_mask is not None:
            attn_mask = attn_mask.to(device=input_ids.device)
            model_kwargs["attention_mask"] = attn_mask

        time_scale_method = getattr(self.config, "time_scale_method", "span")
        t_min, unit_step = compute_time_norm_stats(
            model_kwargs["time_values"],
            attention_mask=attn_mask,
            scale_method=time_scale_method,
        )
        if model_kwargs.get("time_norm_stats") is None and model_kwargs.get("normalize_time", True):
            model_kwargs["time_norm_stats"] = (t_min, unit_step)

        provided_step = model_kwargs.pop("time_step", None)
        if provided_step is not None:
            if not isinstance(provided_step, torch.Tensor):
                provided_step = torch.full(
                    (batch_size, 1),
                    float(provided_step),
                    device=input_ids.device,
                    dtype=model_kwargs["time_values"].dtype,
                )
            else:
                provided_step = provided_step.to(
                    device=input_ids.device,
                    dtype=model_kwargs["time_values"].dtype,
                )
                if provided_step.dim() == 0:
                    provided_step = provided_step.view(1, 1).expand(batch_size, 1)
                elif provided_step.dim() == 1:
                    provided_step = provided_step.unsqueeze(1)
                if provided_step.shape[0] == 1 and batch_size > 1:
                    provided_step = provided_step.expand(batch_size, 1)
            self._internal_time_step = provided_step
        else:
            self._internal_time_step = unit_step.to(
                device=input_ids.device,
                dtype=model_kwargs["time_values"].dtype,
            )

        future_time_values = model_kwargs.pop("future_time_values", None)
        if future_time_values is not None:
            future_time_values = future_time_values.to(
                device=input_ids.device,
                dtype=model_kwargs["time_values"].dtype,
            )
            if future_time_values.dim() == 1:
                future_time_values = future_time_values.unsqueeze(0).expand(batch_size, -1)
            elif future_time_values.shape[0] == 1 and batch_size > 1:
                future_time_values = future_time_values.expand(batch_size, -1)

        if (
            attn_mask is not None
            and attn_mask.dim() == 2
            and attn_mask.shape[1] == model_kwargs["time_values"].shape[1]
        ):
            pos_idx = torch.arange(cur_len, device=input_ids.device).unsqueeze(0).expand(batch_size, -1)
            masked_pos = torch.where(attn_mask > 0, pos_idx, torch.zeros_like(pos_idx))
            last_valid_idx = masked_pos.max(dim=1).values
            batch_indices = torch.arange(batch_size, device=input_ids.device)
            self._last_time_values = model_kwargs["time_values"][batch_indices, last_valid_idx].unsqueeze(1).clone()
        else:
            self._last_time_values = model_kwargs["time_values"][:, -1:].clone()

        gen_step = 0
        if future_time_values is not None and future_time_values.shape[1] > 0:
            model_kwargs["next_target_time_values"] = future_time_values[:, 0:1]
        elif model_kwargs.get("next_target_time_values") is None:
            model_kwargs["next_target_time_values"] = self._last_time_values + self._internal_time_step
        
        while self._has_unfinished_sequences(this_peer_finished, synced_gpus, device=input_ids.device):
            model_inputs = self.prepare_inputs_for_generation(input_ids, **model_kwargs)

            input_length = input_ids.shape[1]

            outputs = self(
                **model_inputs,
                return_dict=True,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                max_horizon_length=max_length - input_length,
            )

            if synced_gpus and this_peer_finished:
                continue

            next_token_logits = outputs.logits[:, -1, :]

            next_tokens_scores = logits_processor(input_ids, next_token_logits)

            if return_dict_in_generate:
                if output_scores:
                    scores += (next_tokens_scores,)
                if output_logits:
                    raw_logits += (next_token_logits,)
                if output_attentions:
                    decoder_attentions += (
                        (outputs.decoder_attentions,) if self.config.is_encoder_decoder else (outputs.attentions,)
                    )
                    if self.config.is_encoder_decoder:
                        cross_attentions += (outputs.cross_attentions,)

                if output_hidden_states:
                    decoder_hidden_states += (
                        (outputs.decoder_hidden_states,)
                        if self.config.is_encoder_decoder
                        else (outputs.hidden_states,)
                    )

            next_tokens = next_tokens_scores

            if eos_token_id is not None:
                if pad_token_id is None:
                    raise ValueError("If `eos_token_id` is defined, make sure that `pad_token_id` is defined.")
                mask = unfinished_sequences.unsqueeze(-1) if next_tokens.dim() == 2 else unfinished_sequences
                next_tokens = next_tokens * mask + pad_token_id * (1 - mask)

            next_tokens = next_tokens.reshape(batch_size, -1, self.config.input_size)
            horizon_length = next_tokens.shape[1]

            input_ids = torch.cat([input_ids, next_tokens], dim=-2)

            if streamer is not None:
                streamer.put(next_tokens.cpu())

            model_kwargs = self._update_model_kwargs_for_generation(
                outputs,
                model_kwargs,
                horizon_length=horizon_length,
                is_encoder_decoder=self.config.is_encoder_decoder,
                future_time_values=future_time_values,
                gen_step=gen_step,
            )
            gen_step += horizon_length

            unfinished_sequences = unfinished_sequences & ~stopping_criteria(input_ids[..., 0], scores)
            this_peer_finished = unfinished_sequences.max() == 0

        if input_ids.shape[1] > max_length:
            input_ids = input_ids[:, :max_length]

        if streamer is not None:
            streamer.end()

        input_ids = input_ids.squeeze(dim=-1).to(input_ids_origin_device)
        
        if return_dict_in_generate:
            if self.config.is_encoder_decoder:
                return GenerateEncoderDecoderOutput(
                    sequences=input_ids,
                    scores=scores,
                    logits=raw_logits,
                    encoder_attentions=encoder_attentions,
                    encoder_hidden_states=encoder_hidden_states,
                    decoder_attentions=decoder_attentions,
                    cross_attentions=cross_attentions,
                    decoder_hidden_states=decoder_hidden_states,
                    past_key_values=model_kwargs.get("past_key_values"),
                )
            else:
                return GenerateDecoderOnlyOutput(
                    sequences=input_ids,
                    scores=scores,
                    logits=raw_logits,
                    attentions=decoder_attentions,
                    hidden_states=decoder_hidden_states,
                    past_key_values=model_kwargs.get("past_key_values"),
                )
        else:
            return input_ids

    def _update_model_kwargs_for_generation(
            self,
            outputs: ModelOutput,
            model_kwargs: Dict[str, Any],
            horizon_length: int = 1,
            is_encoder_decoder: bool = False,
            standardize_cache_format: bool = False,
            future_time_values: Optional[torch.Tensor] = None,
            gen_step: int = 0,
    ) -> Dict[str, Any]:
        model_kwargs["past_key_values"] = self._extract_past_from_model_output(
            outputs, standardize_cache_format=standardize_cache_format
        )

        if getattr(outputs, "state", None) is not None:
            model_kwargs["state"] = outputs.state

        if "token_type_ids" in model_kwargs:
            token_type_ids = model_kwargs["token_type_ids"]
            model_kwargs["token_type_ids"] = torch.cat(
                [token_type_ids, token_type_ids[:, -1:].expand(-1, horizon_length)], dim=-1
            )

        if not is_encoder_decoder:
            if "attention_mask" in model_kwargs and model_kwargs["attention_mask"] is not None:
                attention_mask = model_kwargs["attention_mask"]
                model_kwargs["attention_mask"] = torch.cat(
                    [attention_mask, attention_mask.new_ones((attention_mask.shape[0], horizon_length))], dim=-1
                )
        else:
            if "decoder_attention_mask" in model_kwargs and model_kwargs["decoder_attention_mask"] is not None:
                decoder_attention_mask = model_kwargs["decoder_attention_mask"]
                model_kwargs["decoder_attention_mask"] = torch.cat(
                    [decoder_attention_mask, decoder_attention_mask.new_ones((decoder_attention_mask.shape[0], horizon_length))],
                    dim=-1,
                )

        if "time_values" in model_kwargs and model_kwargs["time_values"] is not None:
            current_time_values = model_kwargs["time_values"]

            if hasattr(self, "_internal_time_step") and self._internal_time_step is not None:
                time_step = self._internal_time_step.to(
                    device=current_time_values.device,
                    dtype=current_time_values.dtype,
                )
            else:
                _, time_step = compute_time_norm_stats(
                    current_time_values,
                    attention_mask=model_kwargs.get("attention_mask"),
                    scale_method=getattr(self.config, "time_scale_method", "span"),
                )
                time_step = time_step.to(
                    device=current_time_values.device,
                    dtype=current_time_values.dtype,
                )

            if (
                future_time_values is not None
                and gen_step + horizon_length <= future_time_values.shape[1]
            ):
                new_time_values = future_time_values[:, gen_step : gen_step + horizon_length]
            elif (
                horizon_length == 1
                and model_kwargs.get("next_target_time_values") is not None
            ):
                nt = model_kwargs["next_target_time_values"].to(
                    device=current_time_values.device,
                    dtype=current_time_values.dtype,
                )
                new_time_values = nt.unsqueeze(1) if nt.dim() == 1 else nt[:, -1:]
            else:
                last_time = getattr(self, "_last_time_values", current_time_values[:, -1:]).to(
                    device=current_time_values.device,
                    dtype=current_time_values.dtype,
                )
                new_time_values = torch.cat(
                    [last_time + time_step * i for i in range(1, horizon_length + 1)],
                    dim=1,
                )

            model_kwargs["time_values"] = torch.cat([current_time_values, new_time_values], dim=1)
            self._last_time_values = new_time_values[:, -1:].clone()

            next_gen_step = gen_step + horizon_length
            if (
                future_time_values is not None
                and next_gen_step < future_time_values.shape[1]
            ):
                model_kwargs["next_target_time_values"] = future_time_values[:, next_gen_step : next_gen_step + 1]
            else:
                model_kwargs["next_target_time_values"] = self._last_time_values + time_step

        if "cache_position" in model_kwargs and model_kwargs["cache_position"] is not None:
            last_pos = model_kwargs["cache_position"][-1:]
            offsets = torch.arange(1, horizon_length + 1, device=last_pos.device, dtype=last_pos.dtype)
            model_kwargs["cache_position"] = last_pos + offsets

        return model_kwargs
