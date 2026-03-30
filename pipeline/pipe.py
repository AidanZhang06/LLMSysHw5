from typing import Any, Iterable, Iterator, List, Optional, Union, Sequence, Tuple, cast

import torch
from torch import Tensor, nn
import torch.autograd
import torch.cuda
from .worker import Task, create_workers
from .partition import _split_module

def _clock_cycles(num_batches: int, num_partitions: int) -> Iterable[List[Tuple[int, int]]]:
    '''Generate schedules for each clock cycle.

    An example of the generated schedule for m=3 and n=3 is as follows:
    
    k (i,j) (i,j) (i,j)
    - ----- ----- -----
    0 (0,0)
    1 (1,0) (0,1)
    2 (2,0) (1,1) (0,2)
    3       (2,1) (1,2)
    4             (2,2)

    where k is the clock number, i is the index of micro-batch, and j is the index of partition.

    Each schedule is a list of tuples. Each tuple contains the index of micro-batch and the index of partition.
    This function should yield schedules for each clock cycle.
    '''
    # BEGIN_HW5_2_1
    for clock in range(num_batches + num_partitions - 1):
        schedule = []
        for partition_idx in range(num_partitions):
            batch_idx = clock - partition_idx
            if 0 <= batch_idx < num_batches:
                schedule.append((batch_idx, partition_idx))
        yield schedule
    # END_HW5_2_1

class Pipe(nn.Module):
    def __init__(
        self,
        module: nn.ModuleList,
        split_size: int = 1,
    ) -> None:
        super().__init__()

        self.split_size = int(split_size)
        self.partitions, self.devices = _split_module(module)
        (self.in_queues, self.out_queues) = create_workers(self.devices)

    def forward(self, x):
        ''' Forward the input x through the pipeline. The return value should be put in the last device.

        Hint:
        1. Divide the input mini-batch into micro-batches.
        2. Generate the clock schedule.
        3. Call self.compute to compute the micro-batches in parallel.
        4. Concatenate the micro-batches to form the mini-batch and return it.
        
        Please note that you should put the result on the last device. Putting the result on the same device as input x will lead to pipeline parallel training failing.
        '''
        # BEGIN_HW5_2_2
        batches = list(x.split(self.split_size))
        schedule = _clock_cycles(len(batches), len(self.partitions))

        for clock_schedule in schedule:
            self.compute(batches, clock_schedule)

        return torch.cat([batch.to(self.devices[-1]) for batch in batches], dim=0)
        # END_HW5_2_2

    def compute(self, batches, schedule: List[Tuple[int, int]]) -> None:
        '''Compute the micro-batches in parallel.

        Hint:
        1. Retrieve the partition and microbatch from the schedule.
        2. Use Task to send the computation to a worker. 
        3. Use the in_queues and out_queues to send and receive tasks.
        4. Store the result back to the batches.
        '''
        partitions = self.partitions
        devices = self.devices

        # BEGIN_HW5_2_2
        batch_index_by_partition = {}

        for batch_idx, partition_idx in schedule:
            partition = partitions[partition_idx]
            device = devices[partition_idx]
            microbatch = batches[batch_idx]

            task = Task(lambda partition=partition, device=device, microbatch=microbatch: partition(microbatch.to(device)))
            self.in_queues[partition_idx].put(task)
            batch_index_by_partition[partition_idx] = batch_idx

        for _, partition_idx in schedule:
            ok, payload = self.out_queues[partition_idx].get()
            if not ok:
                if payload is None:
                    raise RuntimeError("Worker terminated unexpectedly")

                _, exc_value, exc_traceback = payload
                raise exc_value.with_traceback(exc_traceback)

            _, result_batch = payload
            batches[batch_index_by_partition[partition_idx]] = result_batch
        # END_HW5_2_2

