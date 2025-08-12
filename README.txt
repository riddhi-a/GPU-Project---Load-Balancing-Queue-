# Load-Balancing Queue Implementation and Design Notes

We have made a makefile, and written timing codes there so if you run you can get some timings for number of elements enqueued
## Queue Types

We tried to implement three different types of queues that we intended to use as subqueues for the main load-balancing queue:

- **MS Queue** (ref: )
- **LCRQ** (ref: )
- **Farray** (ref: )

---

## Design Implementations

We experimented with different design choices for each queue:

- **MS Queue and LCRQ:** The size of the queue is predefined at the beginning, and memory is allocated from the CPU. Thus, at most, only a fixed number of elements can be enqueued in each queue. Our LCRQ was performing better than stl queue.
- **Farray:** Memory is dynamically allocated from the CPU whenever more space is needed (to avoid expensive CUDA malloc on the GPU). This allows for potentially unbounded enqueue operations.

---

## DCBO Design Choices

### Enqueue

We support batch enqueueing through a two-phase kernel launch:

#### Phase 1:

- We launch `n` threads (one per element in the batch).
- Each thread picks `d` random subqueues, compares their `enq_count`, and chooses the one with the minimum count.
- We maintain an array that tracks how many elements will be enqueued to each subqueue.
- Threads use `atomicAdd` to increment this count for their selected subqueue.

#### Prefix Sum:

- Once Phase 1 is complete, we compute a prefix sum on the CPU to determine memory offsets.
- This helps assign contiguous memory segments to each subqueue for Phase 2.

#### Phase 2:

- We launch a kernel with threads corresponding to the number of elements each subqueue must enqueue.
- Each subqueue handles its assigned batch.
- This entire enqueue process is wrapped in a host function where we pass a batch of elements.

### Dequeue

Dequeueing also follows a two-phase process, similar to enqueueing, with the key difference being that:

- Instead of minimizing `enq_count`, we minimize `deq_count`.
- If a dequeue operation attempts to remove more elements than present (which can happen due to the probabilistic nature of the distribution), we:
  - Track how many elements remain to be dequeued.
  - Relaunch the dequeue kernel until the number of remaining elements stabilizes (i.e., is the same for two consecutive iterations).
- This logic is also encapsulated in a host-side function.

---

## Queue-specific Observations

- **MS Queue:** Due to its linked list-based implementation, integrating it with DCBO degraded performance significantly. We decided not to proceed with large-scale tests using this queue.
- **LCRQ & Farray:** Both performed well, also for practical reasons a 3/4:1 ratio should be maintained between the buffer size of node and the queue size.

In our testing, we found that random dequeue distribution caused slow convergence. Even when subqueues had the capacity to dequeue, randomness in selection could prevent them from being selected.

To address this, especially with LCRQ, we implemented a solution inspired by the double collect method described in the referenced paper:

- If an inner dequeue operation fails (i.e., the selected subqueue is empty), it sequentially attempts to dequeue from other subqueues.
- If the number of remaining elements is unchanged after two iterations, we break out of the loop.

This significantly improved performance.

---

## BFS Testing and Parallel Enqueue Challenges

To test our load-balancing queues, we attempted to integrate them into a BFS (Breadth-First Search) traversal. The goal was to allow nodes at the same BFS level to enqueue their neighbors in parallel, leveraging GPU parallelism.

However, this approach presented some significant challenges:

- For enqueueing neighbors in parallel, each node would need its own prefix sum logic to determine where in memory its neighbors should go.
- Maintaining a local prefix sum per batch is straightforward, but doing this per node in parallel is problematic:
  - We'd need to dynamically malloc on the GPU for each node to get space for prefix sum variables - which is very expensive.
  - Alternatively, using thread-local arrays (in local memory) doesn’t work either, because we cannot pass such arrays to kernels, and they don’t support random writes from other threads.

As a result, we cannot efficiently enqueue from multiple nodes in parallel on the GPU without significant overhead.

---

## Workaround and Observations

To avoid this sequential enqueue behavior:

- One idea is to first collect all neighbors from the nodes being dequeued in parallel.
- Then perform a single batch enqueue using atomic adds from a known offset.
- This still has some sequentiality - roughly O(number of nodes) - but:
  - It's far better aligned with our existing batch enqueue/dequeue infrastructure.
  - Since the maximum size of the neighbor list is at most O(n²) in the worst case, this remains tractable for most graphs.

Thus, fully parallel BFS-level enqueue is impractical, but a hybrid solution using parallel dequeue + batched enqueue should work.

---

## Device-Side Implementation

Earlier, our enqueue and dequeue logic was implemented on the host side. We aimed to bring both to the device side for better integration with CUDA-based graph processing.

### Enqueue

- We used thrust to implement a parallel prefix sum using a reduction-based approach.
- Other host-dependent logic was rewritten to fit CUDA device constraints.

### Dequeue

Moving dequeue was more complex:

- Our original logic relied on checking whether the number of elements remaining to be dequeued was the same across two consecutive iterations.
- However, CUDA does not support waiting for kernel launches to complete from within another kernel.
- Even features like `cudaStreamTailLaunch` don’t help, as they delay parent return but don’t offer proper synchronization.
- We couldn’t find a way to replicate this iteration logic on the device.

However, due to our earlier improvement to LCRQ (inspired by the double collect method), we realized we no longer needed this iterative check. Specifically:

- If a dequeue fails in one subqueue, the system tries others sequentially.
- This naturally avoids the need for repeated kernel launches in most cases.

This conversion was very challenging since we had to implement the exact behaviour without using cudadevicesynchronize. This meant that no code in between two kernel launches had to be there which was dependent on the previous kernel calls. In addition, it proved to be useful to push all  operations at  the start of the function and kernel calls towards the end. Upon reading up about kernel launches in dynamic parallelism, we were assured that the kernels would execute in order since they are pushed into the same stream by default. 

### BFS
After this, we tried to implement the logic for bfs and realized that it was expensive to make and pass around result arrays through various kernel and device functions. So, we made a global array of size n^2 to store the neighbours to enqueue and each node dequeued reserves a slot of size of its degree in this global queue using atomic add and writes to it. Implementing this proved to be challenging. The bfs worked on denser graphs like completely conncted, dandelion graphs but was unfortunately glitching on line graphs. We tried our best to debug the issue upto a grassroot level but could not find it inspite of debugging it for two full days. 


## Final Code Structure

After our implementation and optimization process, our project consists of the following files:

### Individual Queue Implementations

- **lcrq.cu**  
  Implementation of the LCRQ (Linked Concurrent Ring Queue).

- **msq.cu**  
  Implementation of the MS Queue.

- **faaray.cu**  
  Implementation of the Farray queue.

---

### DCBO Logic Implementations

- **dcbo_lcrq.cu**  
  DCBO (Dynamic Concurrent Batch Operations) logic using LCRQ as the subqueue.

- **dcbo_msq.cu**  
  DCBO logic using MS Queue as the subqueue.

- **dcbo_faaray.cu**  
  DCBO logic using Farray as the subqueue.

---

### Optimized Dequeue Version

- **dcbo_lcrq_v2.cu**  
  An optimized version of DCBO with improved dequeue logic, based on LCRQ and incorporating the double collect-inspired optimization.

---

### BFS Testing

- **bfs.cu**  
  BFS (Breadth-First Search) testing code built on top of `dcbo_lcrq_v2.cu`. This file contains the necessary logic and infrastructure to evaluate the queue in the context of parallel graph traversal.(doesn't work properly)

---

## Challenges faced

We faced a huge number of challenges while integrating our subqueues with the d-cbo logic interface. Creating a common api for all teh queues was almost impossible because of the design choices we made while coding the subqueues.
For example, in ordinary farray, a kernel function can be launched interfacing it with the enqueues and dequeues of the subqueue. These enqueue dequeue api's have to be device/kernel functions because, this concurrent d-cbo queue, while used in some algorithm as a bloackbox may be lauched from the kernel as the algorithms themselves might be taking place in the kernel. But in the case of farray d-cbo, the common api could not be integrated. This is because, instead of preallocating memory for the queues, new segment blocks depending on the number of elements enqueued is created and this pool is passed to the kernel. This in addition, also needed a nested kernel call. While implementing for a single subqueue, allocating memory and forwarding it to the kernel seemed easier compared to the d-cbo case where you need to make separate pools for the n-subqueues.

To overcome this, we used a similar prefix-sum approach like batch elemnents to distribute pools to teh subqueues. Also, thrust was used by us initially for prefix sum computation and that had to be changed to a kernel call when the function got converted to a gpu function. Other testing challenges have been included above.

##Results
-We have attached a doc which shows the graphs we have plotted.

##Concepts used
Dynamic parallism: A lot was needed in the final dcbo-bfs code and for the dcbo code of faaray
Synchronization primitives: At certain places in the code (for example computing prefix sum) 
Prefix sum computation taught in class was used.
Streams: We had to build an understanding of streams to validate some code sequences.
Memory: Extensive use of gpu memory + memory transfer has been done
CSR representation of graphs taught in class has been used
Device, host and globabl functions + thrust has been used
CPU-GPU pointer level degugging was done 
The subqueues majorly were based on atomics like FetchandAdd, AtomicCAS etc.
We had to make some logic and design choices while keeping in mind synchonization, efficiency, correct behaviour, scalability. 
