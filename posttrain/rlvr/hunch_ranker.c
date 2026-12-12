// Local, same-compiler transport for synthetic FRSnapshots, not Hunch's artifact ABI.
#include "ranker.h"

// Python supplies whitespace-free task_lab paths and literal command lines.
enum { LINE = 512 };
static void line(char *s) {
    if (!fgets(s, LINE, stdin) || !strchr(s, '\n')) exit(2);
    s[strcspn(s, "\n")] = 0;
}

static void read_pool(FRSnapshot *s, const FRModel *model) {
    char prior[LINE], text[LINE];
    *s = (FRSnapshot){.schema=fr_schema(), .valid=1, .count_scale=model->count_scale,
                      .distance_scale=model->distance_scale, .age_scale=model->age_scale};
    line(text);
    if (sscanf(text, "%zu %zu %d", &s->count, &s->node_count, &s->cwd_node) != 3 ||
        s->count < 2 || s->count > FR_CANDIDATES || s->node_count > FR_NODES ||
        (size_t)s->cwd_node >= s->node_count) exit(2);
    s->masks[FR_M_TREE] = s->masks[FR_M_CWD] = s->masks[FR_M_SESSION] = 1;
    for (size_t n = 0; n < s->node_count; ++n) {
        unsigned dir, distance, above, below;
        line(text);
        if (sscanf(text, "%d %u %u %u %u", &s->parent[n], &dir, &distance, &above, &below) != 5 ||
            s->parent[n] >= (int)n) exit(2);
        if (s->parent[n] >= 0) s->children[s->parent[n]]++;
        float *v = s->nodes[n];
        v[FR_N_PRESENT] = v[dir ? FR_N_DIRECTORY : FR_N_FILE] = 1;
        v[FR_N_DISTANCE] = fr_saturate(distance, s->distance_scale);
        v[FR_N_CWD] = n == (size_t)s->cwd_node;
        v[FR_N_ANCESTOR] = above;
        v[FR_N_DESCENDANT] = below;
        v[FR_N_PARENT_KNOWN] = s->parent[n] >= 0;
    }
    for (size_t n = 0; n < s->node_count; ++n)
        s->nodes[n][FR_N_CHILDREN] = fr_saturate(s->children[n], s->count_scale);

    s->prefix = calloc(LINE, 1);
    s->commands = calloc(s->count, sizeof(char *));
    s->baseline = calloc(s->count, sizeof(float));
    s->features = calloc(s->count, sizeof(FRFeatures));
    line(s->prefix);
    line(prior);
    for (size_t i = 0; i < s->count; ++i) {
        FRFeatures *f = s->features+i;
        f->offer_eligible = 1;
        for (unsigned p = 0; p < FR_PARTS; p++) f->target_nodes[p] = -1;
        s->commands[i] = calloc(LINE, 1);
        line(s->commands[i]);
        strcpy(text, s->commands[i]);
        char previous[LINE];
        strcpy(previous, prior);
        char *word = text, *old = previous;
        unsigned same_exec = 0;
        for (unsigned p = 0; word; ++p) {
            char attrs[LINE], role;
            int node, known;
            line(attrs);
            if (p >= FR_PARTS || sscanf(attrs, "%d %c %d", &node, &role, &known) != 3 ||
                node >= (int)s->node_count) exit(2);
            char *end = strchr(word, ' '), *next = strchr(old, ' ');
            if (end) *end++ = 0;
            if (next) *next++ = 0;
            size_t start = word - text, stop = start + strlen(word);
            float *part = f->parts[p];
            part[FR_P_PRESENT] = part[FR_P_CLOSED] = 1;
            part[p == 0 ? FR_P_EXECUTABLE : *word == '-' ? FR_P_OPTION : FR_P_POSITIONAL] = 1;
            part[FR_P_POSITION] = part[FR_P_LOCAL_POSITION] = (float)p / FR_PARTS;
            part[FR_P_METADATA] = known;
            part[FR_P_TYPED] = stop <= strlen(s->prefix);
            part[FR_P_PARTIAL] = start < strlen(s->prefix) && !part[FR_P_TYPED];
            part[FR_P_FILE] = role == 'f' || role == 'p';
            part[FR_P_DIRECTORY] = role == 'd' || role == 'p';
            if (node >= 0) {
                f->target_nodes[p] = node;
                part[FR_P_PATH_KNOWN] = part[FR_P_PATH_PRESENT] = 1;
                part[FR_P_PATH_DISTANCE] = s->nodes[node][FR_N_DISTANCE];
            }
            // One previous observation at this cwd in the same synthetic session.
            if (!p) same_exec = !strcmp(word, old);
            if (*prior) {
                int match = same_exec && !strcmp(word, old);
                float *e = f->history[0][0];
                e[FR_E_PRESENT] = e[FR_E_LEXICAL] = e[FR_E_CWD_KNOWN] = e[FR_E_SAME_CWD] = 1;
                e[FR_E_SESSION_KNOWN] = e[FR_E_SAME_SESSION] = 1;
                e[FR_E_EXEC_MATCH] = same_exec;
                e[FR_E_FULL_MATCH] = !strcmp(prior, s->commands[i]);
                e[FR_EVENT_BASE+p] = match;
                part[FR_P_GLOBAL_SUPPORT] = part[FR_P_CWD_SUPPORT] = fr_saturate(match, s->count_scale);
            }
            old = next ? next : old + strlen(old);
            word = end;
        }
        for (unsigned scope = 1; scope <= 2; ++scope)
            memcpy(f->history[scope][0], f->history[0][0], sizeof(f->history[0][0]));
        // Synthetic evidence channels and prior, not the unavailable serving generator.
        f->evidence[0] = same_exec;
        f->evidence[1] = f->history[0][0][FR_E_FULL_MATCH];
        s->baseline[i] = fr_saturate(f->evidence[1], s->count_scale);
    }
}

int main(void) {
    FRModel model;
#ifdef FIT
    fr_init(&model, hb_seed);
#else
    if (fread(&model, sizeof(model), 1, stdin) != 1) return 2;
#endif
    char text[LINE];
    while (fgets(text, sizeof(text), stdin)) {
        FRSnapshot *s = calloc(1, sizeof(*s));
        read_pool(s, &model);
#ifdef FIT
        text[strcspn(text, "\n")] = 0;
        size_t target = fr_target(s, text);
        float loss;
        if (!fr_update(&model, s, target, FIT_RATE, &loss)) return 3;
#else
        float scores[FR_CANDIDATES];
        for (size_t i = 0; i < s->count; i++) scores[i] = NAN;
        if (!fr_scores(&model, s, scores) || fwrite(scores, sizeof(float), s->count, stdout) != s->count) return 3;
#endif
        fr_snapshot_free(s);
    }
#ifdef FIT
    if (!model.step || fwrite(&model, sizeof(model), 1, stdout) != 1) return 4;
#endif
    return ferror(stdin) || fflush(stdout);
}
