
#include <cuda_runtime.h>
#include <iostream>
#include <cmath>
#include <chrono>
#include <thrust/scan.h>
#include <thrust/execution_policy.h>
#include <curand_kernel.h>
#include <time.h>
#include <thrust/device_ptr.h>

using namespace std::chrono;
#define BUFFER_SIZE 10000
#define NUM_SUBQUEUES 64
#define D_CHOICES 2

struct alignas(16) Node {
    int deqidx;
    int* items[BUFFER_SIZE];
    int enqidx;
    Node* next;
};

struct FAAArrayQueue {
    Node* head;
    Node* tail;
    int* taken;
    Node** segment_pool;  //segment pool ptr should add
    int pool_index;         //do later int* int conversion 
    unsigned int enq_count;
    unsigned int deq_count; 
};

struct DCBOQueue {
    FAAArrayQueue** subqueues;
    int* enq_counts;
    int* prefix_sum;
    int* pool_pf;
};

__device__ int init[NUM_SUBQUEUES];

// Error check
#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if(err != cudaSuccess) { \
        std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ \
                  << ": " << cudaGetErrorString(err) << "\n"; \
        exit(EXIT_FAILURE); \
    } \
} while(0)

__global__ void init_queue(FAAArrayQueue* queue, Node** segment_pool, int pool_idx) {
    queue->head = segment_pool[0];  
    queue->tail = queue->head;
    queue->taken = nullptr;
    queue->segment_pool = segment_pool;
    queue->pool_index = pool_idx;
    queue->enq_count = 0;
    queue->deq_count = 0;
    queue->head->deqidx = 0;
    queue->head->enqidx = 0;
    queue->head->next = nullptr;
}

__global__ void init_queue_cont(FAAArrayQueue* queue, Node** segment_pool, int pool_idx) {
    queue->segment_pool = segment_pool;
    queue->pool_index = pool_idx;
}

__device__ void enqueue(FAAArrayQueue* queue, int* item) {
    Node* ltail = queue->tail;
    int i = 0;
    while (true) {
        int idx = atomicAdd(&ltail->enqidx, 1);
        if (idx >= BUFFER_SIZE) {
            // Node full, move to next or allocate new
            Node* next = ltail->next;
            if (!next) {
                if (atomicCAS(
                        (unsigned long long*)&ltail->next,
                        (unsigned long long)nullptr,
                        (unsigned long long)queue->segment_pool[(queue->pool_index)]
                    ) == (unsigned long long)nullptr) {
                    // Successful swap 
                    atomicAdd(&queue->pool_index, 1);
                }
                Node* new_node = ltail->next;
                if (!new_node) { printf("pool exhaustion\n"); return; }  // Handle pool exhaustion
                new_node->deqidx = 0;
                new_node->enqidx = 0;
                new_node->next = nullptr;
                ltail = ltail->next;
            } else {
                atomicCAS((unsigned long long*)&queue->tail, 
                          (unsigned long long)ltail, 
                          (unsigned long long)next);
                ltail = next;
            }
            continue;
        }
        if (atomicCAS((unsigned long long*)&ltail->items[idx], 
                      (unsigned long long)nullptr, 
                      (unsigned long long)item) == (unsigned long long)nullptr) {
            atomicAdd(&queue->enq_count, 1);
            return;
        }
    }
}

__device__ int* dequeue(FAAArrayQueue* queue) {
    Node* lhead = queue->head;
    while (true) {
        if (lhead->deqidx >= lhead->enqidx && lhead->next == nullptr)
            break;
        int idx = atomicAdd(&(lhead->deqidx), 1); // atomic increment
        if (idx >= BUFFER_SIZE) {  // Node is drained
            Node* nextNode = lhead->next;
            if (nextNode == nullptr) {    // check 
                break;
            }
            atomicCAS(reinterpret_cast<unsigned long long*>(&queue->head),
                      reinterpret_cast<unsigned long long>(lhead),
                      reinterpret_cast<unsigned long long>(nextNode));
            lhead = nextNode;
            continue;
        }
        int* item = (int*)atomicExch((unsigned long long*)&(lhead->items[idx]),
                                     (unsigned long long)queue->taken);
        if (item == nullptr) {}
        else { atomicAdd(&queue->deq_count, 1); }
        if (item != nullptr && item != queue->taken) {
            return item;
        }
    }
    return nullptr;
}

__device__ void clean_queue_device(FAAArrayQueue* queue) {
    Node* current = queue->head; 
    while (current != nullptr) {
        Node* next_block = current->next;
        delete current;  
        current = next_block;
    }
    delete queue->taken;
    delete queue;
}

__global__ void clean_queue(FAAArrayQueue* queue) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        clean_queue_device(queue);
    }
}

// enq src  kernel
__global__ void enqueue_kernel(FAAArrayQueue* queue, int* items, int numItems) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < numItems) {  
        enqueue(queue, &items[tid]);
    }
}

// deq src kernel 
__global__ void dequeue_kernel(FAAArrayQueue* queue, int numItems, int* results) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < numItems) {
        int* el = dequeue(queue); 
        if (el != nullptr) results[tid + 1] = *el;
    }
}

__global__ void print_queue(FAAArrayQueue* queue) {
    if (threadIdx.x != 0) return;  // Only thread 0 prints
    Node* current = queue->head;
    if (!current) {
        printf("Queue is empty.\n");
        return;
    }
    int node_count = 0;
    while (current != nullptr) {
        printf("Node %d [%p]:\n", node_count++, current);
        for (int i = 0; i < BUFFER_SIZE; ++i) {
            int* item = current->items[i]; // Make sure this is a valid pointer
            if (item != nullptr) {
                printf("Item[%d]: %d\n", i, *item);
            } else {
                //  printf("Item[%d] is null\n", i);
            }
        }
        current = current->next;
        printf("%p\n", current);
        if (current == nullptr) {
            printf("End of queue\n");
        }
    }
}

__global__ void dCBO_enqueue_phase1(FAAArrayQueue** subqueues, int N, int* enq_counts, unsigned long seed) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    curandState_t state;
    curand_init(seed, idx, 0, &state);
    int min_count = INT_MAX;
    int selected = -1;
    for (int i = 0; i < D_CHOICES; i++) {
        int candidate = (curand(&state) % (NUM_SUBQUEUES - 1)) + 1;
        int count = atomicAdd(&subqueues[candidate]->enq_count, 0);
        if (count < min_count) {
            min_count = count;
            selected = candidate;
        }
    }
    if (selected != -1) {
        atomicAdd(&enq_counts[selected], 1);
    }
}

__global__ void dCBO_dequeue_phase1(FAAArrayQueue** subqueues, int N, int* enq_counts, unsigned long seed) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    curandState_t state;
    curand_init(seed, idx, 0, &state);
    int min_count = INT_MAX;
    int selected = -1;
    for (int i = 0; i < D_CHOICES; i++) {
        int candidate = (curand(&state) % (NUM_SUBQUEUES - 1)) + 1;
        int count = atomicAdd(&subqueues[candidate]->deq_count, 0);
        if (count < min_count) {
            min_count = count;
            selected = candidate;
        }
    }
    if (selected != -1) {
        atomicAdd(&enq_counts[selected], 1);
    }
}

struct CeilDivPlusOne {
    __host__ __device__
    int operator()(const int& x) const {
        return ((x + BUFFER_SIZE - 1) / BUFFER_SIZE) + 1;
    }
};

__global__ void dCBO_enqueue_phase2(
    FAAArrayQueue** subqueues,  // array of device queue pointers
    int* batch,                 // full batch of elements
    int* prefix_sum,  
    int N,                      // batch prefix sum, size NUM_SUBQUEUES + 1
    int total_elements,             
    int* pools_prefix,          // pool prefix sum, size NUM_SUBQUEUES + 1
    Node** device_pool          // flat array of Node* pools
) 
{
    int i = threadIdx.x;
    if (i >= NUM_SUBQUEUES) return;
    FAAArrayQueue* d_queue = subqueues[i];
    int batch_start_idx = prefix_sum[i];
    int batch_end_idx = prefix_sum[i + 1];
    if (i == NUM_SUBQUEUES - 1) batch_end_idx = N;
    int num = batch_end_idx - batch_start_idx;
    int pool_start_idx = pools_prefix[i];
    int pool_end_idx = pools_prefix[i + 1];
    if (i == NUM_SUBQUEUES - 1) pool_end_idx = total_elements;
    int numpool = pool_end_idx - pool_start_idx;
    int* batch_per = &batch[batch_start_idx];       // Points to the sub-batch
    Node** pool_per = &device_pool[pool_start_idx]; // Points to the sub-pool
    if (init[i] == 0) {  
        init[i]++;
        d_queue->head = pool_per[0];  
        d_queue->tail = d_queue->head;
        d_queue->taken = nullptr;
        d_queue->segment_pool = pool_per;
        d_queue->pool_index = 1;
        d_queue->enq_count = 0;
        d_queue->deq_count = 0;
        d_queue->head->deqidx = 0;
        d_queue->head->enqidx = 0;
        d_queue->head->next = nullptr;
    } else {
        d_queue->segment_pool = pool_per;
        d_queue->pool_index = 1;
    }
    cudaStream_t local_stream;    
    // Create NON-BLOCKING stream for this subqueue
    cudaStreamCreateWithFlags(&local_stream, cudaStreamNonBlocking);
    int blk = (num + 1023) / 1024;
    enqueue_kernel<<<blk, 1024, 0, local_stream>>>(d_queue, batch_per, num);
    __syncthreads();
}

__global__ void count_total_elements(FAAArrayQueue** subqueues, int* result) {
    __shared__ int local_sum[NUM_SUBQUEUES];
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < NUM_SUBQUEUES) {
        FAAArrayQueue* q = subqueues[idx];
        int count = q->enq_count - q->deq_count;
        local_sum[idx] = max(0, count);  // Safety check
    }
    __syncthreads();
    if (idx == 0) {
        int total = 0;
        for (int i = 0; i < NUM_SUBQUEUES; i++) {
            total += local_sum[i];
        }
        *result = total;
    }
}

void dcbq_enqueue(DCBOQueue* dcbq, int* batch, int N) {
    unsigned long seed = (unsigned long)time(NULL);
    // Phase 1: Candidate selection
    int q=1024;
    dim3 blocks((N + q - 1) / q);

    dCBO_enqueue_phase1<<<blocks, q>>>(dcbq->subqueues, N, dcbq->enq_counts, seed);
    // Catch kernel launch or execution errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA kernel launch error: %s\n", cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }
    cudaDeviceSynchronize();  // Ensure all work is done before moving on
    err = cudaGetLastError();  // Catch post-sync errors
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA post-synchronization error: %s\n", cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }
    int h_enq_counts[NUM_SUBQUEUES];
    // Copy the enq_counts array from device to host
    cudaMemcpy(h_enq_counts, dcbq->enq_counts, NUM_SUBQUEUES * sizeof(int), cudaMemcpyDeviceToHost);
    int* poolsubqueues; // Raw pointer for poolsubqueues on the device
    cudaMalloc(&poolsubqueues, NUM_SUBQUEUES * sizeof(int));  // Allocate space on device for the poolsubqueues array
    thrust::device_ptr<int> d_enq_counts(dcbq->enq_counts);
    thrust::device_ptr<int> d_poolsubqueues(poolsubqueues);
    // transform each enq_count → ceil((count + BUF_SIZE - 1) / BUF_SIZE)
    thrust::transform(
        d_enq_counts,
        d_enq_counts + NUM_SUBQUEUES,
        d_poolsubqueues,
        CeilDivPlusOne()
    );
    int total_elements = thrust::reduce(
        thrust::device,
        d_poolsubqueues,
        d_poolsubqueues + NUM_SUBQUEUES,
        0
    );
    // Step 2: Print on CPU
    thrust::exclusive_scan(thrust::device, 
        dcbq->enq_counts, dcbq->enq_counts + NUM_SUBQUEUES,
        dcbq->prefix_sum);
    thrust::exclusive_scan(
        thrust::device,
        d_poolsubqueues,
        d_poolsubqueues + NUM_SUBQUEUES,
        dcbq->pool_pf
    );
    Node** host_pool = (Node**)malloc(total_elements * sizeof(Node*));
    for (int i = 0; i < total_elements; i++) {
        cudaMalloc(&host_pool[i], sizeof(Node));
    }
    Node** device_pool;
    cudaMalloc(&device_pool, total_elements * sizeof(Node*));
    cudaMemcpy(device_pool, host_pool, total_elements * sizeof(Node*), cudaMemcpyHostToDevice);
    
    dCBO_enqueue_phase2<<<1, NUM_SUBQUEUES>>>(
        dcbq->subqueues,       // FAAArrayQueue<int>**: array of subqueue pointers
        batch,                 // int*: flat array of N items to enqueue
        dcbq->prefix_sum,      // int*: prefix sum array giving starting indices per subqueue
        N,                     // int: total number of elemnst to enq
        total_elements,        // int: total number of items across all subqueues (sum of ceil divisions)
        dcbq->pool_pf,         // int*: prefix array of pool starts for each subqueue
        device_pool            // Node**: flat array of raw device pointers to Node memory
    );
    // Catch kernel launch or execution errors
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA kernel launch error: %s\n", cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }
    cudaDeviceSynchronize();  // Ensure all work is done before moving on
    err = cudaGetLastError();  // Catch post-sync errors
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA post-synchronization error: %s\n", cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }
    FAAArrayQueue* h_subqueues[NUM_SUBQUEUES];
    // Copy the subqueues array from device to host
    cudaMemcpy(h_subqueues, dcbq->subqueues, NUM_SUBQUEUES * sizeof(FAAArrayQueue*), cudaMemcpyDeviceToHost);
    int* d_total;
    int h_total = 0;
    cudaMalloc(&d_total, sizeof(int));
    cudaMemset(d_total, 0, sizeof(int));
    count_total_elements<<<1, NUM_SUBQUEUES>>>(dcbq->subqueues, d_total);
    cudaDeviceSynchronize();
    cudaMemcpy(&h_total, d_total, sizeof(int), cudaMemcpyDeviceToHost);
    printf("Total elements in all subqueues: %d\n", h_total);
    cudaFree(d_total);
}

void dcbq_init(DCBOQueue* dcbq) {
    cudaMalloc(&dcbq->subqueues, NUM_SUBQUEUES * sizeof(FAAArrayQueue*));
    // cudaCheckError();
    FAAArrayQueue* h_subqueues[NUM_SUBQUEUES];
    for (int i = 0; i < NUM_SUBQUEUES; i++) {
        cudaMalloc(&h_subqueues[i], sizeof(FAAArrayQueue));
        FAAArrayQueue temp;
        // ms_queue_init(&temp);
        cudaMemcpy(h_subqueues[i], &temp, sizeof(FAAArrayQueue), cudaMemcpyHostToDevice);
    }
    cudaMemcpy(dcbq->subqueues, h_subqueues, NUM_SUBQUEUES * sizeof(FAAArrayQueue*), cudaMemcpyHostToDevice);
    cudaMalloc(&dcbq->enq_counts, NUM_SUBQUEUES * sizeof(int));
    cudaMemset(dcbq->enq_counts, 0, NUM_SUBQUEUES * sizeof(int));
    cudaMalloc(&dcbq->prefix_sum, (NUM_SUBQUEUES + 1) * sizeof(int));
    cudaMalloc(&dcbq->pool_pf, (NUM_SUBQUEUES + 1) * sizeof(int));
}

void init_new(DCBOQueue* dcbq) {
    cudaMalloc(&dcbq->enq_counts, NUM_SUBQUEUES * sizeof(int));
    cudaMemset(dcbq->enq_counts, 0, NUM_SUBQUEUES * sizeof(int));
    cudaMalloc(&dcbq->prefix_sum, (NUM_SUBQUEUES + 1) * sizeof(int));
    cudaMalloc(&dcbq->pool_pf, (NUM_SUBQUEUES + 1) * sizeof(int));
}

__global__ void faray_dequeue_wrapper(FAAArrayQueue** dcbq, int* enqcounts, int* segment_vec, int* prefixsum, int* res_vec) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    FAAArrayQueue* d_queue = dcbq[idx];
    int num = enqcounts[idx];
    int x = d_queue->enq_count - d_queue->deq_count;
    int num_elements = max(0, x);
    int res = max(0, num - num_elements);
    segment_vec[idx] = res;
    int offset = prefixsum[idx];
    int block_size = 128;
    int num_blocks = (num + block_size - 1) / block_size;
    
    dequeue_kernel<<<num_blocks,block_size>>>(d_queue, num, &res_vec[offset - 1]); 
    __syncthreads();
}

int sum;
int re = 0;

void dcbq_dequeue(DCBOQueue* dcbq, int N) {
    unsigned long seed = (unsigned long)time(NULL);
    int h_enq_counts[NUM_SUBQUEUES];  // Host-side array
    cudaMemcpy(h_enq_counts, dcbq->enq_counts, NUM_SUBQUEUES * sizeof(int), cudaMemcpyDeviceToHost);
    // Phase 1: Candidate selection
    dim3 blocks((N + 1024 - 1) / 1024);
    dCBO_dequeue_phase1<<<blocks, 1024>>>(dcbq->subqueues, N, dcbq->enq_counts, seed);
    // Host-side array
    cudaMemcpy(h_enq_counts, dcbq->enq_counts, NUM_SUBQUEUES * sizeof(int), cudaMemcpyDeviceToHost);
    thrust::exclusive_scan(thrust::device, 
        dcbq->enq_counts, dcbq->enq_counts + NUM_SUBQUEUES,
        dcbq->prefix_sum);
    FAAArrayQueue* h_subqueues[NUM_SUBQUEUES];
    cudaMemcpy(h_subqueues, dcbq->subqueues, NUM_SUBQUEUES * sizeof(FAAArrayQueue*), cudaMemcpyDeviceToHost);
    // Catch kernel launch or execution errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA kernel launch error: %s\n", cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }
    cudaDeviceSynchronize();  // Ensure all work is done before moving on
    err = cudaGetLastError();  // Catch post-sync errors
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA post-synchronization error: %s\n", cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }
    int* d_vec, h_new[NUM_SUBQUEUES];
    cudaMalloc(&d_vec, NUM_SUBQUEUES * sizeof(int));
    cudaMemset(d_vec, 0, NUM_SUBQUEUES * sizeof(int)); 
    int* d_res, h_res[N];
    cudaMalloc(&d_res, N * sizeof(int));
    faray_dequeue_wrapper<<<1, NUM_SUBQUEUES>>>(
        dcbq->subqueues, dcbq->enq_counts, d_vec, dcbq->prefix_sum, d_res
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA Error: %s\n", cudaGetErrorString(err));
    }
    cudaDeviceSynchronize(); 
    cudaMemcpy(h_res, d_res, N * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_new, d_vec, NUM_SUBQUEUES * sizeof(int), cudaMemcpyDeviceToHost);
    sum = 0;
    for (int i = 0; i < NUM_SUBQUEUES; ++i) {
        sum += h_new[i];
    }
}

void dcbq_dequeue_wrapper(DCBOQueue* dcbq, int N) {
    int x = N, y;
    while (true) {
        dcbq_dequeue(dcbq, x);
        int* d_total;
        int h_total = 0;
        cudaMalloc(&d_total, sizeof(int));
        cudaMemset(d_total, 0, sizeof(int));
        count_total_elements<<<1, NUM_SUBQUEUES>>>(dcbq->subqueues, d_total);
        cudaDeviceSynchronize();
        cudaMemcpy(&h_total, d_total, sizeof(int), cudaMemcpyDeviceToHost);
        printf("Total elements in all subqueues: %d\n", h_total);
        cudaFree(d_total);
        if (x == sum || sum == 0) break;
        init_new(dcbq);
        x = sum; 
    }
}

int main() {
    int h_init[NUM_SUBQUEUES] = {0}; // host-side initialized array
    cudaMemcpyToSymbol(init, h_init, sizeof(h_init));
    DCBOQueue dcbq;
    dcbq_init(&dcbq);
    int N = 160000;
    int h_batch[N];
    for (int i = 0; i < N; i++) h_batch[i] = i + 1;
    int* d_batch;
    cudaMalloc(&d_batch, N * sizeof(int));
    cudaMemcpy(d_batch, h_batch, N * sizeof(int), cudaMemcpyHostToDevice);
    

   

    auto start = high_resolution_clock::now();
    dcbq_enqueue(&dcbq, d_batch, N);
    auto end = high_resolution_clock::now();
    auto duration=duration_cast<microseconds>(end-start);
    printf("Time enq: %lld\n",duration.count());
    printf("After enqueues:\n");
    
    init_new(&dcbq);

    auto start2 = high_resolution_clock::now();
    dcbq_dequeue_wrapper(&dcbq, N);
    auto end2 = high_resolution_clock::now();
    auto duration2=duration_cast<microseconds>(end2-start2);
    printf("Time deq: %lld\n",duration2.count());
}
