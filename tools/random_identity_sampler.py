# tools/random_identity_sampler.py
import random, math
from torch.utils.data.sampler import Sampler

class RandomIdentitySampler(Sampler):
    """P×K 采样器：每个 batch 选 P 个 ID，每个 ID 采 K 张图 -> P*K=batch_size"""
    def __init__(self, pid2idxs, batch_size, num_instances):
        self.pid2idxs = {pid: list(idxs) for pid, idxs in pid2idxs.items()}
        self.pids = list(pid2idxs.keys())
        self.num_instances = int(num_instances)
        self.batch_size = int(batch_size)
        assert self.batch_size % self.num_instances == 0
        self._prepare()

    def _prepare(self):
        self.pid_batches = {}
        for pid, idxs in self.pid2idxs.items():
            if len(idxs) < self.num_instances:
                idxs = idxs + random.choices(idxs, k=self.num_instances - len(idxs))
            random.shuffle(idxs)
            self.pid_batches[pid] = [idxs[i:i+self.num_instances]
                                     for i in range(0, len(idxs), self.num_instances)]

    def __iter__(self):
        p_per_batch = self.batch_size // self.num_instances
        avail_pids = [pid for pid, chunks in self.pid_batches.items() if len(chunks) > 0]
        batch = []
        while len(avail_pids) >= p_per_batch:
            selected = random.sample(avail_pids, p_per_batch)
            for pid in selected:
                batch.extend(self.pid_batches[pid].pop(0))
                if len(self.pid_batches[pid]) == 0:
                    avail_pids.remove(pid)
            yield from batch
            batch = []

    def __len__(self):
        p_per_batch = self.batch_size // self.num_instances
        total_chunks = sum(len(chunks) for chunks in self.pid_batches.values())
        return (total_chunks // p_per_batch) * self.batch_size
