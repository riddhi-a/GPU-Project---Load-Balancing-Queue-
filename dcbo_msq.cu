%%writefile msq.cu
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include <thrust/scan.h>
#include <thrust/execution_policy.h>
#include <curand_kernel.h>
#include <time.h>

#define cudaCheckError() { \
    cudaError_t e = cudaGetLastError(); \
    if (e != cudaSuccess) { \
        printf("CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
        exit(EXIT_FAILURE); \
    } \
}

#define NUM_SUBQUEUES 64
#define D_CHOICES 2
#define BLOCK_SIZE 128
#define MAX_NODES 2048 // or some suitable value
#define EMPTY_IDX -1

typedef struct {
    int value;
    long long next;
} node_t;

typedef struct {
    long long head;
    long long tail;
    node_t nodes[MAX_NODES];
    int free_list;
    unsigned int enq_count;  
    unsigned int deq_count;
} ms_queue_t;

// Helper functions
__host__ __device__ int idx_from_combined(long long combined) {
    return (int)((unsigned long long)combined & 0x00000000FFFFFFFF);
}

__host__ __device__ unsigned int count_from_combined(long long combined) {
    return (unsigned int)(combined >> 32);
}

__host__ __device__ long long make_combined(int idx, unsigned int count) {
    return ((long long)count << 32) | (unsigned int)(idx & 0xFFFFFFFF);
}

// Initialize queue
__host__ void ms_queue_init(ms_queue_t* queue) {
    for (int i = 1; i < MAX_NODES - 1; i++) {
        queue->nodes[i].next = i + 1;
    }
    queue->nodes[MAX_NODES - 1].next = EMPTY_IDX;
    queue->free_list = 1;

    queue->nodes[0].value = 0;
    queue->nodes[0].next = EMPTY_IDX;
    queue->head = queue->tail = make_combined(0, 0);
    queue->enq_count = 0;  
    queue->deq_count = 0;
}
// Node allocation
__device__ int node_alloc(ms_queue_t* queue) {
    int free_idx;
    while (1) {
        free_idx = queue->free_list;
        if (free_idx == EMPTY_IDX) return EMPTY_IDX;

        int next_free = idx_from_combined(queue->nodes[free_idx].next);
        if (atomicCAS(&queue->free_list, free_idx, next_free) == free_idx) {
            __threadfence();
            return free_idx;
        }
    }
}

// Node freeing
__device__ void node_free(ms_queue_t* queue, int node_idx) {
    int current_free;
    while (1) {
        current_free = queue->free_list;
        queue->nodes[node_idx].next = current_free;
        if (atomicCAS(&queue->free_list, current_free, node_idx) == current_free) {
            __threadfence();
            return;
        }
    }
}
// Enqueue operation
__device__ bool ms_queue_enqueue(ms_queue_t* queue, int value) {
    int node_idx = node_alloc(queue);
    if (node_idx == EMPTY_IDX) return false;

    queue->nodes[node_idx].value = value;
    queue->nodes[node_idx].next = EMPTY_IDX;

    while (1) {
        long long tail = queue->tail;
        int tail_idx = idx_from_combined(tail);
        unsigned int tail_count = count_from_combined(tail);

        long long next = queue->nodes[tail_idx].next;
        int next_idx = idx_from_combined(next);

        if (tail != queue->tail) continue;

        if (next_idx == EMPTY_IDX) {
            long long new_next = make_combined(node_idx, count_from_combined(next) + 1);
            if (atomicCAS((unsigned long long*)&queue->nodes[tail_idx].next,
                          (unsigned long long)next,
                          (unsigned long long)new_next) == (unsigned long long)next) {
                long long new_tail = make_combined(node_idx, tail_count + 1);
                atomicCAS((unsigned long long*)&queue->tail,
                          (unsigned long long)tail,
                          (unsigned long long)new_tail);

                atomicAdd(&queue->enq_count, 1); 
                return true;
            }
        } else {
            long long new_tail = make_combined(next_idx, tail_count + 1);
            atomicCAS((unsigned long long*)&queue->tail,
                      (unsigned long long)tail,
                      (unsigned long long)new_tail);
            
        }
    }
}

// Dequeue operation
__device__ bool ms_queue_dequeue(ms_queue_t* queue, int* value) {
    while (1) {
        long long head = queue->head;
        int head_idx = idx_from_combined(head);
        unsigned int head_count = count_from_combined(head);

        long long tail = queue->tail;
        int tail_idx = idx_from_combined(tail);

        long long next = queue->nodes[head_idx].next;
        int next_idx = idx_from_combined(next);

        if (head != queue->head) continue;

        if (head_idx == tail_idx) {
            if (next_idx == EMPTY_IDX) return false;
            long long new_tail = make_combined(next_idx, count_from_combined(tail) + 1);
            atomicCAS((unsigned long long*)&queue->tail,
                      (unsigned long long)tail,
                      (unsigned long long)new_tail);
        } else {
            if (next_idx == EMPTY_IDX) continue;

            *value = queue->nodes[next_idx].value;
            long long new_head = make_combined(next_idx, head_count + 1);
            if (atomicCAS((unsigned long long*)&queue->head,
                          (unsigned long long)head,
                          (unsigned long long)new_head) == (unsigned long long)head) {
                __threadfence();
                node_free(queue, head_idx);
                atomicAdd(&queue->deq_count, 1);
                return true;
            }
        }
    }
}

// Debug kernel to print queue state
__device__ void debug_queue(ms_queue_t* queue) {
    printf("[Device Queue State]\n");
    printf("Head: %d (%u)\n", idx_from_combined(queue->head), count_from_combined(queue->head));
    printf("Tail: %d (%u)\n", idx_from_combined(queue->tail), count_from_combined(queue->tail));

    int head_idx = idx_from_combined(queue->head);
    int current = idx_from_combined(queue->nodes[head_idx].next);

    printf("Linked List:");
    while (current != EMPTY_IDX) {
        printf(" %d", queue->nodes[current].value);
        current = idx_from_combined(queue->nodes[current].next);
    }
    /*printf("\nFree List:");
    int free_node = queue->free_list;
    while (free_node != EMPTY_IDX) {
        printf(" %d", free_node);
        free_node = idx_from_combined(queue->nodes[free_node].next);
    }*/
    printf("\nEnqueue Count: %u\n", queue->enq_count);
    printf("Dequeue Count: %u\n", queue->deq_count);

    printf("\n\n");
}

__global__ void reset_enq_counts_kernel(int* enq_counts) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < NUM_SUBQUEUES) {
        enq_counts[idx] = 0;
    }
}

// Enqueue kernel
__global__ void test_enqueue(ms_queue_t* queue, int* values, int n, int r) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        bool success = ms_queue_enqueue(queue, values[r + tid]);
        if (!success) printf("Enqueue failed at thread %d\n", tid);
    }
}

// Dequeue kernel
__global__ void test_dequeue(ms_queue_t* queue, int* out,int n) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    // if (tid < x) {
    //     int val;
    //     while (!ms_queue_dequeue(queue, &val)) {}
    //     atomicAdd(success_count, 1);
    // }
    if (tid < n) {
        int val;
        if (ms_queue_dequeue(queue, &val)) out[tid] = val;
        else out[tid] = -1;
    }
}

// Host function to print queue contents
void host_print_queue(ms_queue_t* q) {
    printf("[Host Queue State]\n");
    printf("Head: %d (%u)\n", idx_from_combined(q->head), count_from_combined(q->head));
    printf("Tail: %d (%u)\n", idx_from_combined(q->tail), count_from_combined(q->tail));

    int head_idx = idx_from_combined(q->head);
    int current = idx_from_combined(q->nodes[head_idx].next);

    printf("Linked List:");
    while (current != EMPTY_IDX) {
        printf(" %d", q->nodes[current].value);
        current = idx_from_combined(q->nodes[current].next);
    }
    printf("\nFree List:");
    int free_node = q->free_list;
    while (free_node != EMPTY_IDX) {
        printf(" %d", free_node);
        free_node = idx_from_combined(q->nodes[free_node].next);
    }
    printf("Enqueue Count: %u\n", q->enq_count);
    printf("Dequeue Count: %u\n", q->deq_count);
    printf("\n\n");
}

// ---- DCBO Structs ----
typedef struct {
    ms_queue_t** subqueues;
    int* enq_counts;
    int* prefix_sum;
} DCBO_MSQueue;


void dcbo_msqueue_init(DCBO_MSQueue* dcbq) {
    ms_queue_t* h_subqueues[NUM_SUBQUEUES];
    for (int i = 0; i < NUM_SUBQUEUES; i++) {
        cudaMalloc(&h_subqueues[i], sizeof(ms_queue_t));
        ms_queue_t temp;
        ms_queue_init(&temp);
        cudaMemcpy(h_subqueues[i], &temp, sizeof(ms_queue_t), cudaMemcpyHostToDevice);
    }
    cudaMalloc(&dcbq->subqueues, NUM_SUBQUEUES * sizeof(ms_queue_t*));
    cudaMemcpy(dcbq->subqueues, h_subqueues, NUM_SUBQUEUES * sizeof(ms_queue_t*), cudaMemcpyHostToDevice);

    cudaMalloc(&dcbq->enq_counts, NUM_SUBQUEUES * sizeof(int));
    cudaMemset(dcbq->enq_counts, 0, NUM_SUBQUEUES * sizeof(int));
    cudaMalloc(&dcbq->prefix_sum, (NUM_SUBQUEUES + 1) * sizeof(int));
}


__global__ void sum_enq_counts_kernel(ms_queue_t** subqueues, int* result) {
    __shared__ int local_sum;

    if (threadIdx.x == 0) local_sum = 0;
    __syncthreads();

    int idx = threadIdx.x;
    if (idx < NUM_SUBQUEUES) {
        atomicAdd(&local_sum, subqueues[idx]->enq_count - subqueues[idx]->deq_count);
    }

    __syncthreads();

    if (threadIdx.x == 0) {
        *result = local_sum;
    }
}

__global__ void dCBO_enqueue_phase1_msqueue(ms_queue_t** subqueues, int N, int* enq_counts, unsigned long seed) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    curandState_t state;
    curand_init(seed, idx, 0, &state);
    int min_count = INT_MAX;
    int selected = -1;
    for(int i = 0; i < D_CHOICES; i++) {
        int candidate = curand(&state) % NUM_SUBQUEUES;
        int count = atomicAdd(&subqueues[candidate]->enq_count, 0);
        if(count < min_count) {
            min_count = count;
            selected = candidate;
        }
    }
    if(selected != -1) {
        atomicAdd(&enq_counts[selected], 1);
    }
}

__global__ void dCBO_enqueue_phase2_msqueue(
    ms_queue_t** subqueues, int* batch, int* prefix_sum,int N)
    {
    int subq_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (subq_id >= NUM_SUBQUEUES) return;

    int start = prefix_sum[subq_id];
    int end;
    if(subq_id!=NUM_SUBQUEUES-1)
    {end   = prefix_sum[subq_id + 1];}
    else
    {
        end=N;
    }
    int n= end - start;
    if (n <= 0) return;
    int block_size = 128;
    int num_blocks = (n + block_size - 1) / block_size;

    // Launch test_enqueue for this subqueue
    test_enqueue<<<num_blocks, block_size>>>(subqueues[subq_id], batch, n, start);
    }
__global__ void debug_all_queues(ms_queue_t** subqueues) {

    for(int i=0;i<NUM_SUBQUEUES;i++)
        {
           printf("Subqueue %d:\n", i);
           debug_queue(subqueues[i]);
        } 
}
 __global__ void print_enq_counts_and_prefix_sum(const int* enq_counts, const int* prefix_sum, int size) {
    printf("enq_counts:\n");
    for (int i = 0; i < size; ++i) {
        printf("enq_counts[%d] = %d\n", i, enq_counts[i]);
    }
    printf("\nprefix_sum:\n");
    for (int i = 0; i <= size; ++i) { // prefix_sum has size+1 elements
        printf("prefix_sum[%d] = %d\n", i, prefix_sum[i]);
    }
}
__global__ void dCBO_dequeue_phase1_msqueue(ms_queue_t** subqueues, int N, int* enq_counts, unsigned long seed) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    curandState_t state;
    curand_init(seed, idx, 0, &state);
    int min_count = INT_MAX;
    int selected = -1;
    for(int i = 0; i < D_CHOICES; i++) {
        int candidate = curand(&state) % NUM_SUBQUEUES;
        int count = atomicAdd(&subqueues[candidate]->deq_count, 0);
        if(count < min_count) {
            min_count = count;
            selected = candidate;
        }
    }
    if(selected != -1) {
        atomicAdd(&enq_counts[selected], 1);
    }
}
 
void dcbq_enqueue_msqueue(DCBO_MSQueue* dcbq, int* batch, int N) {
    unsigned long seed = (unsigned long)time(NULL);
    dim3 blocks((N + BLOCK_SIZE - 1) / BLOCK_SIZE);
    reset_enq_counts_kernel<<<blocks, BLOCK_SIZE>>>(dcbq->enq_counts);
    cudaDeviceSynchronize();
    dCBO_enqueue_phase1_msqueue<<<blocks, BLOCK_SIZE>>>(dcbq->subqueues, N, dcbq->enq_counts, seed);
    cudaDeviceSynchronize();

    thrust::exclusive_scan(thrust::device, 
                          dcbq->enq_counts, dcbq->enq_counts + NUM_SUBQUEUES,
                          dcbq->prefix_sum);
    int block_size = 32;
    cudaDeviceSynchronize();  
    // After exclusive_scan
//print_enq_counts_and_prefix_sum<<<1,1>>>(dcbq->enq_counts, dcbq->prefix_sum, NUM_SUBQUEUES);
cudaDeviceSynchronize();

    int num_blocks = (NUM_SUBQUEUES + block_size - 1) / block_size;
    dCBO_enqueue_phase2_msqueue<<<num_blocks, block_size>>>(dcbq->subqueues, batch, dcbq->prefix_sum,N);
    cudaDeviceSynchronize();   
    
    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    cudaMemset(d_result, 0, sizeof(int));  // Optional but safe
    
    sum_enq_counts_kernel<<<1, NUM_SUBQUEUES>>>(dcbq->subqueues, d_result);
    cudaDeviceSynchronize();
    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    
    printf("Total  count here: %d\n", h_result);
    int num_prev = h_result;

}

__global__ void dCBO_dequeue_phase2_msqueue(
    ms_queue_t** subqueues, int* prefix_sum, int N, int* result) {
   
        int subq_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (subq_id >= NUM_SUBQUEUES) return;

    int start = prefix_sum[subq_id];
    int end = (subq_id != NUM_SUBQUEUES - 1) ? prefix_sum[subq_id + 1] : N;
    int n = end - start;
    if (n <= 0) return;
    int block_size = 128;
    int num_blocks = (n + block_size - 1) / block_size;
    test_dequeue<<<num_blocks, block_size>>>(subqueues[subq_id], &result[start] ,n);


}

int dcbq_dequeue_msqueue(DCBO_MSQueue* dcbq, int N) {
    unsigned long seed = (unsigned long)time(NULL);
    int blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;

    reset_enq_counts_kernel<<<blocks, BLOCK_SIZE>>>(dcbq->enq_counts);
cudaDeviceSynchronize();
    dCBO_dequeue_phase1_msqueue<<<blocks, BLOCK_SIZE>>>(dcbq->subqueues, N, dcbq->enq_counts, seed);
    cudaDeviceSynchronize();

    thrust::exclusive_scan(thrust::device,
                          dcbq->enq_counts, dcbq->enq_counts + NUM_SUBQUEUES,
                          dcbq->prefix_sum);
    cudaDeviceSynchronize();

    int block_size = 32;
    int num_blocks = (NUM_SUBQUEUES + block_size - 1) / block_size;
    int* result;
    cudaMalloc((void**)&result, N * sizeof(int));
    
    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    cudaMemset(d_result, 0, sizeof(int));  // Optional but safe
    
    sum_enq_counts_kernel<<<1, NUM_SUBQUEUES>>>(dcbq->subqueues, d_result);
    cudaDeviceSynchronize();
    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    
    printf("Total  count: %d\n", h_result);
    int num_prev = h_result;
    

    dCBO_dequeue_phase2_msqueue<<<num_blocks, block_size>>>(
        dcbq->subqueues, dcbq->prefix_sum, N, result);
    
    cudaDeviceSynchronize();
    
        int* d_result1;
        cudaMalloc(&d_result1, sizeof(int));
        cudaMemset(d_result1, 0, sizeof(int));  // Optional but safe
        
        sum_enq_counts_kernel<<<1, NUM_SUBQUEUES>>>(dcbq->subqueues, d_result1);
        cudaDeviceSynchronize();
        int h_result1;
        cudaMemcpy(&h_result1, d_result1, sizeof(int), cudaMemcpyDeviceToHost);
        
        printf("Total  count new: %d\n", h_result1);
        int num_after = h_result1;
    int res=0;
    if(num_prev - num_after < N){res = N - num_prev + num_after;}
    return res;


}

void dcbq_dequeue_msqueue_iter(DCBO_MSQueue* dcbq, int N){

    int x=N,y;
    while(true){
    y=dcbq_dequeue_msqueue( dcbq, x);
    if(x==y || y==0)break;
    x=y;

    }

} 

int main() {
    DCBO_MSQueue dcbq_msqueue;
    dcbo_msqueue_init(&dcbq_msqueue);

    int N1=1000;
    int h_batch[N1];
    for(int i = 0; i < N1; i++) h_batch[i] = i + 1;
    int* d_batch;
    cudaMalloc(&d_batch, N1 * sizeof(int));
    cudaMemcpy(d_batch, h_batch, N1 * sizeof(int), cudaMemcpyHostToDevice);
    dcbq_enqueue_msqueue(&dcbq_msqueue, d_batch, N1);
    dcbq_enqueue_msqueue(&dcbq_msqueue, d_batch, N1);
    dcbq_dequeue_msqueue_iter(&dcbq_msqueue, 1000);
    cudaFree(d_batch);
    
    return 0;
}