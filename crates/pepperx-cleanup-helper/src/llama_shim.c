#include "llama.h"

#include <string.h>

static void pepperx_noop_log(enum ggml_log_level level, const char * text, void * user) {
    (void) level;
    (void) text;
    (void) user;
}

void pepperx_backend_init(void) {
    llama_log_set(pepperx_noop_log, NULL);
    llama_backend_init();
}

struct llama_model * pepperx_load(const char * path, int32_t n_gpu_layers) {
    struct llama_model_params params = llama_model_default_params();
    params.n_gpu_layers = n_gpu_layers;
    return llama_model_load_from_file(path, params);
}

struct llama_context * pepperx_context(
    struct llama_model * model,
    uint32_t n_ctx,
    uint32_t n_batch,
    int32_t n_threads
) {
    struct llama_context_params params = llama_context_default_params();
    params.n_ctx = n_ctx;
    params.n_batch = n_batch;
    params.n_ubatch = n_batch;
    params.n_threads = n_threads;
    params.n_threads_batch = n_threads;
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
