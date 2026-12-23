#include <stdio.h>
#include <stdlib.h>
#include "sample.h"

int *load_ids(int T, int *out_samples)
{
    if (out_samples == NULL) return NULL;
    *out_samples = 0;

    if (T <= 0) {
        fprintf(stderr, "load_ids: T 必须大于 0\n");
        return NULL;
    }

    FILE *f = fopen("./finetune_data/clean/ids.txt", "r");
    if (!f) {
        perror("open ids.txt");
        return NULL;
    }

    int cap = 1024;
    int *buf = (int *)malloc(sizeof(int) * (size_t)cap);
    if (!buf) {
        fclose(f);
        return NULL;
    }

    int cnt = 0;
    int x;
    while (fscanf(f, "%d", &x) == 1) {
        if (cnt >= cap) {
            cap *= 2;
            int *newbuf = (int *)realloc(buf, sizeof(int) * (size_t)cap);
            if (!newbuf) {
                free(buf);
                fclose(f);
                return NULL;
            }
            buf = newbuf;
        }
        buf[cnt++] = x;
    }
    fclose(f);

    int samples = (cnt - 1) / T;
    if (samples <= 0) {
        free(buf);
        fprintf(stderr, "错误：token 总数为 %d，不够切出 1 条样本（至少需要 %d 个，T=%d）\n",
                cnt, T + 1, T);
        return NULL;
    }

    int *ids = (int *)malloc(sizeof(int) * (size_t)samples * (size_t)(T + 1));
    if (!ids) {
        free(buf);
        return NULL;
    }

    for (int k = 0; k < samples; k++) {
        for (int c = 0; c <= T; c++) {
            ids[(size_t)k * (T + 1) + c] = buf[(size_t)k * T + c];
        }
    }

    free(buf);
    *out_samples = samples;
    return ids;
}

void free_load_ids(int *ids)
{
    free(ids);
}
