#include "arg.h"
#include "log.h"
#include "common.h"
#include "sampling.h"
#include "speculative.h"
#include "llama.h"
#include "chat.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <clocale>
#include <string>
#include <vector>

/**
 * Experimental CLI for HPD-Parsing's Hierarchical Parallel Decoding (HPD).
 *
 * The model decodes a "layout" branch greedily; every <FORK> token it emits marks
 * a point where a "content" branch should continue from the shared prefix. This
 * tool replays each fork point on a second sequence (llama_memory_seq_cp copies the
 * layout branch's KV cache up to and including the <FORK> token), decodes that
 * content branch starting from a <CHILD> token, then splices the branches back
 * together in fork order. This mirrors generate_hpd() in HPD-Parsing's
 * modeling_internvl_chat.py, using llama.cpp's native multi-sequence KV cache
 * instead of that reference's manual cache cropping.
 *
 * <FORK>/<CHILD> token ids are specific to this checkpoint (config.json:
 * fork_token_id / child_token_id).
 *
 * If the model was converted with its P-MTP head (see convert_hf_to_gguf.py's
 * nextn/MTP support for Qwen3), both the layout branch and every content branch
 * are decoded with self-speculative MTP acceleration instead of plain
 * token-by-token decoding, using the same generic draft-mtp machinery as
 * `--spec-type draft-mtp` in llama-cli.
 */

static const llama_token HPD_FORK_TOKEN  = 151679; // <FORK>
static const llama_token HPD_CHILD_TOKEN = 151680; // <CHILD>

static const llama_seq_id SEQ_LAYOUT  = 0;
static const llama_seq_id SEQ_CONTENT = 1;

static void show_additional_info(int /*argc*/, char ** argv) {
    LOG(
        "Experimental CLI for HPD-Parsing hierarchical parallel decoding\n\n"
        "Usage: %s [options] -m <model> --mmproj <mmproj> --image <image> -p <prompt>\n\n"
        "  -m, --mmproj, --image and -p are required\n"
        "  -n sets the max new tokens per branch (layout branch and each content branch)\n"
        "  P-MTP self-speculative decoding is used automatically if the model has it\n",
        argv[0]
    );
}

struct hpd_cli_context {
    mtmd::context_ptr ctx_vision;
    common_init_result_ptr llama_init;

    llama_model       * model;
    llama_context     * lctx;
    const llama_vocab * vocab;
    common_sampler     * smpl;
    llama_batch          batch;
    int                  n_batch;

    mtmd::bitmaps bitmaps;
    common_chat_templates_ptr tmpls;
    bool use_jinja = false;

    // P-MTP self-speculative decoding (see setup_speculative()); spec_dft owns
    // the second (MTP) context/model handle, spec is the generic draft-mtp
    // driver shared across both branch sequences. Declared in this order so
    // spec (which references spec_dft's context) is destroyed first.
    common_speculative_init_result_ptr spec_dft;
    common_speculative_ptr             spec;
    bool                                mtp = false;

    hpd_cli_context(common_params & params) : llama_init(common_init_from_params(params)) {
        model = llama_init->model();
        lctx  = llama_init->context();
        vocab = llama_model_get_vocab(model);

        common_params_sampling sparams;
        sparams.temp     = 0.0f;
        sparams.samplers = { COMMON_SAMPLER_TYPE_TEMPERATURE }; // pure greedy, no penalties
        smpl = common_sampler_init(model, sparams);

        batch = llama_batch_init(1, 0, 1);
        n_batch = params.n_batch;

        if (!model || !lctx) {
            exit(1);
        }

        tmpls = common_chat_templates_init(model, params.chat_template);
        use_jinja = params.use_jinja;

        mtmd_context_params mparams = mtmd_context_params_default();
        mparams.use_gpu         = params.mmproj_use_gpu;
        mparams.print_timings   = true;
        mparams.n_threads       = params.cpuparams.n_threads;
        mparams.flash_attn_type = params.flash_attn_type;
        mparams.warmup          = params.warmup;
        mparams.image_min_tokens = params.image_min_tokens;
        mparams.image_max_tokens = params.image_max_tokens;
        ctx_vision.reset(mtmd_init_from_file(params.mmproj.path.c_str(), model, mparams));
        if (!ctx_vision.get()) {
            LOG_ERR("Failed to load vision model from %s\n", params.mmproj.path.c_str());
            exit(1);
        }
    }

    ~hpd_cli_context() {
        llama_batch_free(batch);
        common_sampler_free(smpl);
    }

    bool load_media(const std::string & fname) {
        auto res = mtmd_helper_bitmap_init_from_file(ctx_vision.get(), fname.c_str(), false);
        if (!res.bitmap) {
            return false;
        }
        bitmaps.entries.emplace_back(res.bitmap);
        return true;
    }

    // sets up self-speculative P-MTP decoding if the model was converted with
    // its nextn/MTP head; called after the prompt has been evaluated, matching
    // examples/speculative-simple.cpp's ordering. no-op (mtp stays false) for
    // GGUFs without an MTP head.
    void setup_speculative(common_params & params) {
        if (llama_model_n_layer_nextn(model) <= 0) {
            return;
        }

        params.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        spec_dft = common_speculative_init_from_params(params, model, lctx);
        if (!spec_dft || !spec_dft->context()) {
            LOG_WRN("%s: failed to create MTP draft context, continuing without speculative decoding\n", __func__);
            spec_dft.reset();
            return;
        }

        params.speculative.draft.ctx_tgt = lctx;
        params.speculative.draft.ctx_dft = spec_dft->context();
        // one shared driver tracks both branch sequences (SEQ_LAYOUT, SEQ_CONTENT)
        spec.reset(common_speculative_init(params.speculative, /*n_seq=*/2));
        mtp = true;
        LOG_INF("%s: P-MTP head detected -- self-speculative decoding enabled\n", __func__);
    }
};

// tokenize + decode the user prompt and its image onto SEQ_LAYOUT
//
// HPD-Parsing's own reference (src/hpd_parsing/conversation.py's 'internvl2_5'
// template, used unconditionally by generate_hpd()) always prepends this exact
// system message; omitting it is a real prompt mismatch, not cosmetic -- see
// LLAMA_CPP.md.
static int eval_prompt(hpd_cli_context & ctx, const std::string & prompt, llama_pos & n_past) {
    common_chat_msg sys_msg;
    sys_msg.role    = "system";
    sys_msg.content = "\xe4\xbd\xa0\xe6\x98\xaf\xe4\xb9\xa6\xe7\x94\x9f\xc2\xb7\xe4\xb8\x87\xe8\xb1\xa1\xef\xbc\x8c\xe8\x8b\xb1\xe6\x96\x87\xe5\x90\x8d\xe6\x98\xafInternVL\xef\xbc\x8c\xe6\x98\xaf\xe7\x94\xb1\xe4\xb8\x8a\xe6\xb5\xb7\xe4\xba\xba\xe5\xb7\xa5\xe6\x99\xba\xe8\x83\xbd\xe5\xae\x9e\xe9\xaa\x8c\xe5\xae\xa4\xe3\x80\x81\xe6\xb8\x85\xe5\x8d\x8e\xe5\xa4\xa7\xe5\xad\xa6\xe5\x8f\x8a\xe5\xa4\x9a\xe5\xae\xb6\xe5\x90\x88\xe4\xbd\x9c\xe5\x8d\x95\xe4\xbd\x8d\xe8\x81\x94\xe5\x90\x88\xe5\xbc\x80\xe5\x8f\x91\xe7\x9a\x84\xe5\xa4\x9a\xe6\xa8\xa1\xe6\x80\x81\xe5\xa4\xa7\xe8\xaf\xad\xe8\xa8\x80\xe6\xa8\xa1\xe5\x9e\x8b\xe3\x80\x82";

    common_chat_msg msg;
    msg.role    = "user";
    msg.content = prompt;

    // common_chat_format_single() only returns the delta after 'past' messages
    // (meant for continuing an already-decoded conversation), which would strip
    // the system turn right back out since nothing else has been decoded yet.
    // Render the full prompt directly instead.
    common_chat_templates_inputs inputs;
    inputs.use_jinja             = ctx.use_jinja;
    inputs.messages              = { sys_msg, msg };
    inputs.add_generation_prompt = true;
    std::string formatted = common_chat_templates_apply(ctx.tmpls.get(), inputs).prompt;

    mtmd_input_text text;
    text.text          = formatted.data();
    text.text_len       = formatted.size();
    text.add_special   = true;
    text.parse_special = true;

    mtmd::input_chunks chunks(mtmd_input_chunks_init());
    auto bitmaps_c_ptr = ctx.bitmaps.c_ptr();
    int32_t res = mtmd_tokenize(ctx.ctx_vision.get(), chunks.ptr.get(), &text,
                                 bitmaps_c_ptr.data(), bitmaps_c_ptr.size());
    if (res != 0) {
        LOG_ERR("Unable to tokenize prompt, res = %d\n", res);
        return 1;
    }

    res = mtmd_helper_eval_chunks(ctx.ctx_vision.get(), ctx.lctx, chunks.ptr.get(),
                                   n_past, SEQ_LAYOUT, ctx.n_batch, true, &n_past);
    if (res != 0) {
        LOG_ERR("Unable to eval prompt chunks, res = %d\n", res);
        return 1;
    }
    return 0;
}

// greedily decode on seq_id, starting from the token whose logits are already
// available from the previous llama_decode call, until EOG or max_new_tokens
static llama_tokens decode_branch_greedy(hpd_cli_context & ctx, llama_seq_id seq_id, llama_pos & n_past,
                                          int max_new_tokens, bool record_forks, std::vector<llama_pos> * fork_positions) {
    llama_tokens out;
    for (int i = 0; i < max_new_tokens; i++) {
        llama_token token = common_sampler_sample(ctx.smpl, ctx.lctx, -1);
        common_sampler_accept(ctx.smpl, token, true);

        if (llama_vocab_is_eog(ctx.vocab, token)) {
            break;
        }

        out.push_back(token);
        if (record_forks && token == HPD_FORK_TOKEN) {
            fork_positions->push_back(n_past);
        }

        common_batch_clear(ctx.batch);
        common_batch_add(ctx.batch, token, n_past++, {seq_id}, true);
        if (llama_decode(ctx.lctx, ctx.batch)) {
            LOG_ERR("failed to decode token on seq %d\n", seq_id);
            break;
        }
    }
    return out;
}

// same contract as decode_branch_greedy(), but drafts and verifies several
// tokens per step using the model's P-MTP head (common's generic draft-mtp
// speculative driver). Output is identical to decode_branch_greedy() -- greedy
// speculative decoding always reproduces the target's own argmax sequence --
// just faster.
static llama_tokens decode_branch_speculative(hpd_cli_context & ctx, llama_seq_id seq_id, llama_pos & n_past,
                                               int max_new_tokens, bool record_forks, std::vector<llama_pos> * fork_positions) {
    llama_tokens out;

    llama_token id_last = common_sampler_sample(ctx.smpl, ctx.lctx, -1);
    common_sampler_accept(ctx.smpl, id_last, true);
    if (llama_vocab_is_eog(ctx.vocab, id_last) || max_new_tokens <= 0) {
        return out;
    }
    out.push_back(id_last);
    if (record_forks && id_last == HPD_FORK_TOKEN) {
        fork_positions->push_back(n_past);
    }

    static const llama_tokens no_prompt; // draft-mtp doesn't consult prompt history; only non-null-ness is required
    common_speculative_begin(ctx.spec.get(), seq_id, no_prompt);

    llama_batch batch = llama_batch_init((int32_t) llama_n_batch(ctx.lctx), 0, 1);
    llama_tokens draft;
    bool stopped = false;

    while (!stopped && (int) out.size() < max_new_tokens) {
        common_speculative_get_draft_params(ctx.spec.get(), seq_id) = {
            /* .drafting = */ true,
            /* .n_max    = */ std::max(0, max_new_tokens - (int) out.size() - 1),
            /* .n_past   = */ n_past,
            /* .id_last  = */ id_last,
            /* .prompt   = */ &no_prompt,
            /* .result   = */ &draft,
        };
        common_speculative_draft(ctx.spec.get());

        // evaluate the target on [id_last, draft0, draft1, ...]; id_last sits
        // at n_past, draft[i] at n_past+1+i
        common_batch_clear(batch);
        common_batch_add(batch, id_last, n_past, {seq_id}, true);
        for (size_t i = 0; i < draft.size(); ++i) {
            common_batch_add(batch, draft[i], n_past + 1 + (llama_pos) i, {seq_id}, true);
        }
        if (llama_decode(ctx.lctx, batch)) {
            LOG_ERR("failed to decode speculative batch on seq %d\n", seq_id);
            break;
        }

        // undo draft()'s own speculative writes into the draft context's KV
        // cache (it decoded [id_last, draft...] there to produce the draft
        // tokens) so process() below can cleanly redo that same range with the
        // now-verified target hidden states, without a position conflict
        llama_memory_seq_rm(llama_get_memory(ctx.spec_dft->context()), seq_id, n_past, -1);

        // captures the target's nextn hidden states for this batch into the
        // draft-mtp driver's internal state (used by the next draft() call),
        // and re-decodes them into the draft context to keep it in sync
        if (!common_speculative_process(ctx.spec.get(), batch)) {
            LOG_ERR("failed to process speculative batch on seq %d\n", seq_id);
            break;
        }

        llama_tokens ids = common_sampler_sample_and_accept_n(ctx.smpl, ctx.lctx, draft);
        GGML_ASSERT(!ids.empty());

        common_speculative_accept(ctx.spec.get(), seq_id, (uint16_t) (ids.size() - 1));

        // drop any unaccepted draft tokens from the KV cache (both contexts --
        // process() may have spent the draft context ahead on the full,
        // not-yet-verified draft range)
        llama_memory_seq_rm(llama_get_memory(ctx.lctx), seq_id, n_past + (llama_pos) ids.size(), -1);
        llama_memory_seq_rm(llama_get_memory(ctx.spec_dft->context()), seq_id, n_past + (llama_pos) ids.size(), -1);

        for (size_t i = 0; i < ids.size() && !stopped; ++i) {
            const llama_pos pos = n_past + 1 + (llama_pos) i;
            id_last = ids[i];
            if (llama_vocab_is_eog(ctx.vocab, id_last)) {
                stopped = true;
                break;
            }
            out.push_back(id_last);
            if (record_forks && id_last == HPD_FORK_TOKEN) {
                fork_positions->push_back(pos);
            }
            if ((int) out.size() >= max_new_tokens) {
                stopped = true;
            }
        }
        n_past += (llama_pos) ids.size();
        draft.clear(); // consumed; common_speculative_draft() requires an empty result vector
    }

    llama_batch_free(batch);
    return out;
}

static llama_tokens decode_branch(hpd_cli_context & ctx, llama_seq_id seq_id, llama_pos & n_past,
                                   int max_new_tokens, bool record_forks, std::vector<llama_pos> * fork_positions) {
    if (ctx.mtp) {
        return decode_branch_speculative(ctx, seq_id, n_past, max_new_tokens, record_forks, fork_positions);
    }
    return decode_branch_greedy(ctx, seq_id, n_past, max_new_tokens, record_forks, fork_positions);
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    ggml_time_init();

    common_params params;
    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_MTMD, show_additional_info)) {
        return 1;
    }

    if (params.mmproj.path.empty() || params.image.size() != 1 || params.prompt.empty()) {
        show_additional_info(argc, argv);
        LOG_ERR("ERR: -m, --mmproj, exactly one --image and -p are required\n");
        return 1;
    }

    // one shared prefix (layout branch) + one reusable slot for content branches,
    // decoded serially; kv_unified is required since content branches copy a large
    // shared prefix from the layout branch's cache
    params.n_parallel = 2;
    params.kv_unified = true;

    mtmd_helper_log_set(common_log_default_callback, nullptr);
    ggml_backend_load_all();

    hpd_cli_context ctx(params);
    LOG_INF("%s: loading model: %s\n", __func__, params.model.path.c_str());
    LOG_WRN("WARN: This is an experimental CLI for HPD-Parsing's hierarchical parallel decoding.\n");

    if (!ctx.load_media(params.image[0])) {
        return 1; // error already printed by libmtmd
    }

    std::string prompt = params.prompt;
    if (prompt.find(mtmd_default_marker()) == std::string::npos) {
        prompt = mtmd_default_marker() + prompt;
    }

    int max_new_tokens = params.n_predict < 0 ? 2048 : params.n_predict;

    llama_pos n_past = 0;
    if (eval_prompt(ctx, prompt, n_past)) {
        return 1;
    }

    ctx.setup_speculative(params);

    std::vector<llama_pos> fork_positions;
    llama_tokens layout_tokens = decode_branch(ctx, SEQ_LAYOUT, n_past, max_new_tokens, true, &fork_positions);

    LOG_INF("%s: layout branch: %zu tokens, %zu fork points\n", __func__, layout_tokens.size(), fork_positions.size());

    llama_memory_t mem = llama_get_memory(ctx.lctx);
    std::vector<llama_tokens> content_branches;
    for (llama_pos fork_pos : fork_positions) {
        llama_memory_seq_rm(mem, SEQ_CONTENT, -1, -1);
        llama_memory_seq_cp(mem, SEQ_LAYOUT, SEQ_CONTENT, 0, fork_pos + 1);
        if (ctx.mtp) {
            // the draft context is separate from the target and isn't touched by
            // the seq_rm/seq_cp above; each new child must start it fresh too
            llama_memory_seq_rm(llama_get_memory(ctx.spec_dft->context()), SEQ_CONTENT, -1, -1);
        }

        llama_pos content_n_past = fork_pos + 1;
        common_batch_clear(ctx.batch);
        common_batch_add(ctx.batch, HPD_CHILD_TOKEN, content_n_past, {SEQ_CONTENT}, true);
        if (llama_decode(ctx.lctx, ctx.batch)) {
            LOG_ERR("failed to decode <CHILD> token for fork at pos %d\n", fork_pos);
            return 1;
        }
        if (ctx.mtp) {
            // seed the content branch's first draft round with this decode's real
            // hidden state (otherwise round 1 drafts from an all-zero placeholder)
            common_speculative_process(ctx.spec.get(), ctx.batch);
        }
        content_n_past++;

        content_branches.push_back(decode_branch(ctx, SEQ_CONTENT, content_n_past, max_new_tokens, false, nullptr));
    }

    // splice: replace each <FORK> in the layout stream with <CHILD> followed by
    // that fork's content branch, in fork order
    llama_tokens final_tokens;
    size_t branch_idx = 0;
    for (llama_token token : layout_tokens) {
        if (token == HPD_FORK_TOKEN) {
            final_tokens.push_back(HPD_CHILD_TOKEN);
            if (branch_idx < content_branches.size()) {
                const auto & branch = content_branches[branch_idx++];
                final_tokens.insert(final_tokens.end(), branch.begin(), branch.end());
            }
        } else {
            final_tokens.push_back(token);
        }
    }

    std::string text = common_detokenize(ctx.lctx, final_tokens, false);
    LOG("\n%s\n", text.c_str());

    llama_perf_context_print(ctx.lctx);
    return 0;
}
