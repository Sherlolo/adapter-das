import torch
import aiter_ag32_private as native

def eligible(comm,output,input):
    return (comm is not None and not comm.disabled and comm.world_size==32
      and comm.transport=='fabric' and input.is_cuda and input.dtype==torch.bfloat16
      and output.dtype==input.dtype and input.device==output.device==comm.device
      and input.is_contiguous() and output.is_contiguous() and input.ndim==output.ndim==2
      and input.shape[1]==7168
      and tuple(output.shape)==(input.shape[0]*32,*input.shape[1:])
      and 0<input.numel()<=256*7168 and input.numel()%8==0
      and input.data_ptr()%16==output.data_ptr()%16==0)

def gather(comm,output,input,blocks=16):
    if not eligible(comm,output,input):raise ValueError('private AG32 unsupported input/communicator')
    staging=comm._pool['input'];rank=comm.rank
    if input.numel()*2>staging.max_size:raise ValueError('private AG32 staging capacity')
    native.all_gather32(comm._ptr,input.data_ptr(),output.data_ptr(),input.numel(),
       staging.data_ptr,staging.max_size,torch.cuda.current_stream(input.device).cuda_stream,rank,blocks)
    return output

def inspect(comm):
    staging=comm._pool['input']
    return native.inspect_handle(comm._ptr,staging.data_ptr,comm.rank)
