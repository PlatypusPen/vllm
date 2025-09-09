# SPDX-License-Identifier: Apache-2.0
from vllm.v1.request import Request, RequestStatus


def check_stop(request: Request, max_model_len: int) -> bool:
    if (request.num_tokens >= max_model_len
            or request.num_output_tokens >= request.max_tokens):
        request.status = RequestStatus.FINISHED_LENGTH_CAPPED
        return True

    sampling_params = request.sampling_params
    last_token_id = request.output_token_ids[-1]
    if (not sampling_params.ignore_eos
            and last_token_id == request.eos_token_id):
        request.status = RequestStatus.FINISHED_STOPPED
        return True

    if last_token_id in (sampling_params.stop_token_ids or ()):
        request.status = RequestStatus.FINISHED_STOPPED
        request.stop_reason = last_token_id
        return True
    return False

def add_token_and_check_stop(token_ids: list[int], request: Request, max_model_len: int):
    remain_len = min(max_model_len - request.num_tokens, request.max_tokens - request.num_output_tokens)
    if remain_len <= 0:
        request.status = RequestStatus.FINISHED_LENGTH_CAPPED
        return True, 0

    possible_len = min(len(token_ids), remain_len)

    true_idx = 0
    sampling_params = request.sampling_params

    for true_idx, last_token_id in enumerate(token_ids[:possible_len], 1):
        if (not sampling_params.ignore_eos
                and last_token_id == request.eos_token_id):
            request.append_output_token_ids(token_ids[:true_idx])
            request.status = RequestStatus.FINISHED_STOPPED
            return True, true_idx

        if last_token_id in (sampling_params.stop_token_ids or ()):
            request.append_output_token_ids(token_ids[:true_idx])
            request.status = RequestStatus.FINISHED_STOPPED
            request.stop_reason = last_token_id
            return True, true_idx

    request.append_output_token_ids(token_ids[:true_idx])

    if remain_len - true_idx <= 0:
        request.status = RequestStatus.FINISHED_LENGTH_CAPPED
        return True, true_idx

    return False, true_idx
