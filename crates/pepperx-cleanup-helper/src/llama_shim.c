#include "llama.h"

#include <pthread.h>
#include <stdio.h>
#include <string.h>

#define PEPPERX_LOG_CAP 4096

static pthread_mutex_t pepperx_log_mu = PTHREAD_MUTEX_INITIALIZER;
static char pepperx_log_buf[PEPPERX_LOG_CAP];
static size_t pepperx_log_len = 0;
static enum ggml_log_level pepperx_log_last_level = GGML_LOG_LEVEL_NONE;

static int pepperx_log_wanted(enum ggml_log_level level) {
    if (level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN) {
        pepperx_log_last_level = level;
        return 1;
    }
    if (level == GGML_LOG_LEVEL_CONT &&
        (pepperx_log_last_level == GGML_LOG_LEVEL_ERROR ||
         pepperx_log_last_level == GGML_LOG_LEVEL_WARN)) {
        return 1;
    }
    if (level != GGML_LOG_LEVEL_CONT) {
        pepperx_log_last_level = level;
    }
    return 0;
}

static void pepperx_log_append(const char * text) {
    size_t n = strlen(text);
    if (n == 0) {
        return;
    }
    if (n >= PEPPERX_LOG_CAP) {
        text += n - (PEPPERX_LOG_CAP - 1);
        n = PEPPERX_LOG_CAP - 1;
        pepperx_log_len = 0;
    } else if (pepperx_log_len + n >= PEPPERX_LOG_CAP) {
        size_t drop = pepperx_log_len + n - (PEPPERX_LOG_CAP - 1);
        memmove(pepperx_log_buf, pepperx_log_buf + drop, pepperx_log_len - drop);
        pepperx_log_len -= drop;
    }
    memcpy(pepperx_log_buf + pepperx_log_len, text, n);
    pepperx_log_len += n;
    pepperx_log_buf[pepperx_log_len] = '\0';
}

static void pepperx_stderr_log(enum ggml_log_level level, const char * text, void * user) {
    (void) user;
    if (text == NULL) {
        return;
    }
    pthread_mutex_lock(&pepperx_log_mu);
    if (!pepperx_log_wanted(level)) {
        pthread_mutex_unlock(&pepperx_log_mu);
        return;
    }
    fputs(text, stderr);
    fflush(stderr);
    pepperx_log_append(text);
    pthread_mutex_unlock(&pepperx_log_mu);
}

void pepperx_clear_log(void) {
    pthread_mutex_lock(&pepperx_log_mu);
    pepperx_log_len = 0;
    pepperx_log_buf[0] = '\0';
    pepperx_log_last_level = GGML_LOG_LEVEL_NONE;
    pthread_mutex_unlock(&pepperx_log_mu);
}

int32_t pepperx_copy_last_log(char * buf, int32_t cap) {
    int32_t n;

    if (buf == NULL || cap <= 0) {
        return 0;
    }
    pthread_mutex_lock(&pepperx_log_mu);
    n = (int32_t) pepperx_log_len;
    if (n >= cap) {
        n = cap - 1;
    }
    memcpy(buf, pepperx_log_buf, (size_t) n);
    buf[n] = '\0';
    pthread_mutex_unlock(&pepperx_log_mu);
    return n;
}

void pepperx_backend_init(void) {
    llama_log_set(pepperx_stderr_log, NULL);
    llama_backend_init();
}

struct llama_model * pepperx_load(const char * path, int32_t n_gpu_layers) {
    struct llama_model_params params = llama_model_default_params();
    params.n_gpu_layers = n_gpu_layers;
    pepperx_clear_log();
    return llama_model_load_from_file(path, params);
}

struct llama_context * pepperx_context(
    struct llama_model * model,
    uint32_t n_ctx,
    uint32_t n_batch,
    int32_t n_threads,
    bool op_offload
) {
    struct llama_context_params params = llama_context_default_params();
    params.n_ctx = n_ctx;
    params.n_batch = n_batch;
    params.n_ubatch = n_batch;
    params.n_threads = n_threads;
    params.n_threads_batch = n_threads;
    // When false, host-resident layers stay on the CPU. When true, llama.cpp
    // may copy those weights to the GPU for each operation.
    params.op_offload = op_offload;
    pepperx_clear_log();
    return llama_init_from_model(model, params);
}

void pepperx_memory_clear(struct llama_context * ctx) {
    llama_memory_clear(llama_get_memory(ctx), true);
}

int32_t pepperx_tokenize(
    const struct llama_vocab * vocab,
    const char * text,
    llama_token * tokens,
    int32_t cap
) {
    return llama_tokenize(vocab, text, (int32_t) strlen(text), tokens, cap, true, false);
}

int32_t pepperx_decode(
    struct llama_context * ctx,
    const llama_token * tokens,
    int32_t n,
    llama_pos start,
    bool logits_last_only
) {
    struct llama_batch_ext * batch = llama_batch_ext_init(ctx);
    if (batch == NULL) {
        return -1;
    }
    for (int32_t i = 0; i < n; i++) {
        int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        if (idx < 0) {
            llama_batch_ext_free(batch);
            return -1;
        }
        llama_pos pos = start + i;
        if (!llama_batch_ext_set_pos(batch, idx, &pos)) {
            llama_batch_ext_free(batch);
            return -1;
        }
        bool logits = !logits_last_only || i == n - 1;
        llama_batch_ext_set_output_logits(batch, idx, logits);
    }
    int32_t rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    llama_batch_ext_free(batch);
    return rc;
}

struct llama_sampler * pepperx_sampler(float temperature) {
    struct llama_sampler_chain_params params = llama_sampler_chain_default_params();
    struct llama_sampler * chain = llama_sampler_chain_init(params);
    llama_sampler_chain_add(chain, llama_sampler_init_temp(temperature));
    llama_sampler_chain_add(chain, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
    return chain;
}

llama_token pepperx_sample(struct llama_sampler * sampler, struct llama_context * ctx) {
    return llama_sampler_sample(sampler, ctx, -1);
}

int32_t pepperx_piece(const struct llama_vocab * vocab, llama_token token, char * buf, int32_t cap) {
    return llama_token_to_piece(vocab, token, buf, cap, 0, false);
}
