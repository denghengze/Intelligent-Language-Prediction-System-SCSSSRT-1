#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include "model.h"
#include "loader.h"
#include "kvcache.h"
#include "vocab_dict.h"

#define REP_PENALTY 1.15f
#define REP_WINDOW  48

static int char_to_id(const char* ch) {
    for (int i = 4; i < VOCAB_SIZE; i++)
        if (strcmp(vocab_dict[i], ch) == 0) return i;
    return 3;
}

/*重复惩罚，针对最近token*/
static void penalty(float* logits, const int* hist, int n) {
    for (int i = 0; i < n; i++) {
        int t = hist[i];
        if (t < 4 || t >= VOCAB_SIZE) continue;
        if (logits[t] > 0) logits[t] /= REP_PENALTY;
        else logits[t] *= REP_PENALTY;
    }
}

int main(void) {
    system("chcp 65001 > nul");
    srand((unsigned int)time(NULL));

    Model m;
    load_weights(&m, "../checkpoints/weights.bin");

    char* prompt = (char*)malloc(100000);
    int* all_ids = (int*)malloc(100000 * sizeof(int));
    if (!prompt || !all_ids) return 1;

    printf("请输入开头(按回车确认): ");
    fflush(stdout);
    if (!fgets(prompt, 100000, stdin)) prompt[0] = '\0';
    prompt[strcspn(prompt, "\r\n")] = '\0';

    int plen = 0;
    char ch[8];
    for (char* p = prompt; *p && plen < 100000; ) {
        int len = 1;
        unsigned char c = (unsigned char)*p;
        if ((c & 0xE0) == 0xC0) len = 2;
        else if ((c & 0xF0) == 0xE0) len = 3;
        else if ((c & 0xF8) == 0xF0) len = 4;
        memcpy(ch, p, len); ch[len] = '\0';
        all_ids[plen] = char_to_id(ch);
        plen++ ;
        p += len;
    }
    if (plen == 0) { printf("未解析到字符\n"); return 0; }

    KVCache cache;
    kv_init(&cache);
    Matrix* logits = model_prefill(all_ids, plen, &m, &cache);
    printf("%s", prompt);
    fflush(stdout);

    
    int max_new = 300;


    for (int step = 0; step < max_new && logits; step++) {
        float* row = logits->data;
        int win = cache.len < REP_WINDOW ? cache.len : REP_WINDOW;
        penalty(row, all_ids + cache.len - win, win);
        for (int i = 0; i < 4; i++) row[i] = -1e9f;

        int next = sample_token(row, VOCAB_SIZE, TEMPERATURE);
        if (strcmp(vocab_dict[next], "\n") != 0) printf("%s", vocab_dict[next]);
        fflush(stdout);

        if (cache.len >= SEQ_LEN) { matrix_free(logits); logits = NULL; break; }
        all_ids[cache.len] = next;
        matrix_free(logits);
        logits = model_step(next, &m, &cache);
    }

    printf("\n");
    matrix_free(logits);
    kv_free(&cache);
    free_model(&m);
    free(prompt);
    free(all_ids);
    return 0;
}
