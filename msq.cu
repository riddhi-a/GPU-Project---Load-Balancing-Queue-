#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include<chrono>
using namespace std::chrono;

#define cudaCheckError() { \
    cudaError_t e = cudaGetLastError(); \
    if (e != cudaSuccess) { \
        printf("CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
        exit(EXIT_FAILURE); \
    } \
}

#define MAX_NODES 5000
#define EMPTY_IDX -1
#define N 512
#define MAX_THREADS 64
#define BLOCK_SIZE 1024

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
__global__ void debug_queue(ms_queue_t* queue) {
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
    printf("\nFree List:");
    int free_node = queue->free_list;
    while (free_node != EMPTY_IDX) {
        printf(" %d", free_node);
        free_node = idx_from_combined(queue->nodes[free_node].next);
    }
    printf("Enqueue Count: %u\n", queue->enq_count);
    printf("Dequeue Count: %u\n", queue->deq_count);

    printf("\n\n");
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
__global__ void test_dequeue(ms_queue_t* queue, int x, int* success_count) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < x) {
        int val;
        while (!ms_queue_dequeue(queue, &val)) {}
        atomicAdd(success_count, 1);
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

int main() {
    ms_queue_t h_queue;
    ms_queue_init(&h_queue);
    // Device queue setup
    ms_queue_t* d_queue;
    cudaMalloc(&d_queue, sizeof(ms_queue_t));
    cudaMemcpy(d_queue, &h_queue, sizeof(ms_queue_t), cudaMemcpyHostToDevice);

    // Enqueue test values
    int h_values[N];
    for (int i = 0; i < N; i++) h_values[i] = i;

    int* d_values;
    cudaMalloc(&d_values, N * sizeof(int));
    cudaMemcpy(d_values, h_values, N * sizeof(int), cudaMemcpyHostToDevice);

    dim3 blocks((N + BLOCK_SIZE - 1) / BLOCK_SIZE);
    auto start = high_resolution_clock::now();
    test_enqueue<<<blocks, BLOCK_SIZE>>>(d_queue, d_values, N,128);
    cudaDeviceSynchronize();
    auto end = high_resolution_clock::now();
    auto duration=duration_cast<microseconds>(end-start);
    printf("Time enq: %lld\n",duration.count());
    cudaCheckError();

    int* d_success;
    cudaMalloc(&d_success, sizeof(int));
    cudaMemset(d_success, 0, sizeof(int));
    auto start2 = high_resolution_clock::now();
    test_dequeue<<<blocks, BLOCK_SIZE>>>(d_queue, N, d_success);
    cudaDeviceSynchronize();
    auto end2 = high_resolution_clock::now();
    auto duration2=duration_cast<microseconds>(end2-start2);
    printf("Time deq: %lld\n",duration2.count());
    cudaCheckError();

    // ms_queue_t h_after_enqueue;
    // cudaMemcpy(&h_after_enqueue, d_queue, sizeof(ms_queue_t), cudaMemcpyDeviceToHost);
    // host_print_queue(&h_after_enqueue);

    // int initial_content[N], initial_size = 0;
    // int current_initial = idx_from_combined(h_after_enqueue.nodes[0].next);
    // while (current_initial != EMPTY_IDX) {
    //     initial_content[initial_size++] = h_after_enqueue.nodes[current_initial].value;
    //     current_initial = idx_from_combined(h_after_enqueue.nodes[current_initial].next);
    // }

    // // Create reference copy
    // ms_queue_t* d_initial;
    // cudaMalloc(&d_initial, sizeof(ms_queue_t));
    // cudaMemcpy(d_initial, d_queue, sizeof(ms_queue_t), cudaMemcpyDeviceToDevice);

    /*for (int x = 1; x <= 512; x++) {
        // Restore initial state
        cudaMemcpy(d_queue, d_initial, sizeof(ms_queue_t), cudaMemcpyDeviceToDevice);

        // Track successful dequeues
        int* d_success;
        cudaMalloc(&d_success, sizeof(int));
        cudaMemset(d_success, 0, sizeof(int));

        test_dequeue<<<1, x>>>(d_queue, x, d_success);
        cudaDeviceSynchronize();
        cudaCheckError();

        // Get actual dequeued count
        int h_success = 0;
        cudaMemcpy(&h_success, d_success, sizeof(int), cudaMemcpyDeviceToHost);
        cudaFree(d_success);

        // Verify remaining elements
        ms_queue_t h_after;
        cudaMemcpy(&h_after, d_queue, sizeof(ms_queue_t), cudaMemcpyDeviceToHost);
        //host_print_queue(&h_after);

        int remaining_size = initial_size - h_success;
        int current_head_idx = idx_from_combined(h_after.head);
        int current = idx_from_combined(h_after.nodes[current_head_idx].next);
        bool valid = (remaining_size >= 0);

        for (int i = 0; valid && i < remaining_size; i++) {
            if (current == EMPTY_IDX ||
                h_after.nodes[current].value != initial_content[h_success + i]) {
                valid = false;
                break;
            }
            current = idx_from_combined(h_after.nodes[current].next);
        }
        if (current != EMPTY_IDX) valid = false; // Extra elements
        //host_print_queue(&h_after);
        //printf("x=%3d: Dequeued %d items - %s\n", x, h_success, valid ? "PASS" : "FAIL");
    }*/

    // Cleanup
    cudaFree(d_queue);
    // cudaFree(d_initial);
    cudaFree(d_values);
    return 0;
}