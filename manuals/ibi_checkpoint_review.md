# IBI ResNet-18 AE 权重复核

每次训练的 `logs/<run>/checkpoint_index.json` 记录权重、步数、文件大小和 SHA-256。
索引中的 `HOLD` 是初始保护状态。源训练结束后，等待所有依赖该权重的实验完成并验收，
包括预训练时点比较、OOD 微调、复验和图表复核。没有复核记录的权重一律保留。

## 人工标记

在每个 run 目录新建 `opinions.json`。下面的示例仍有未完成的下游工作，
两项意见都会暂缓生效。用索引里的实际 run 名、相对路径和完整 SHA-256 替换示例。

```json
{
  "run": "<run>",
  "source_accepted": true,
  "downstream_closed": false,
  "closed_dependencies": ["source_acceptance"],
  "pending": ["微调及交换实验待验收"],
  "decisions": {
    "snapshots/step_0000000.pt": {
      "sha256": "<sha256>",
      "decision": "keep",
      "reason": "配对初始化基线"
    },
    "snapshots/step_0000250.pt": {
      "sha256": "<sha256>",
      "decision": "candidate",
      "reason": "示例。该时点的分析已归档，相关下游任务均已另存独立权重"
    }
  }
}
```

复核每个下游任务的输出和后续续训依赖，将实验编号和依据写入各自的 `reason`。
逐项将训练索引 `pending` 内已经完成复核的名字原样抄入 `closed_dependencies`。
遗漏任何一项都会维持保护。将额外未完成的事项列入意见文件的 `pending`。
确实全部关闭后才可填写 `"downstream_closed": true` 和 `"pending": []`。
这两个字段由研究人员确认，程序不会从队列为空推断实验已经验收。

从项目根目录提交 Slurm 步骤。权重校验需要逐文件读取，请避免在训练写入时执行。

```bash
RUN='logs/<run>'
srun -p ws-ia -N 1 --gres=gpu:1 --cpus-per-task=1 --mem=4G --time=00:20:00 \
  bash -lc 'set -e
    source /home/xuanjie.liu/miniconda3/etc/profile.d/conda.sh
    conda activate xuanjie
    cd /home/xuanjie.liu/Projects/variance-versus-invariance
    python -m ibi_resnet.review "$1" --opinions "$1/opinions.json"' bash "$RUN"
```

## 复核结果

校验通过后，工具以原子替换方式写入该 run 的 `checkpoint_review.json`，
保留完整意见、索引哈希、每个文件的有效状态及阻塞原因。不会改写权重或训练索引。

| 状态 | 处理方式 |
|---|---|
| HOLD | 保留。依赖未关闭、缺少训练完成记录、缺少意见或属于受保护权重 |
| KEEP | 保留。已验收并明确指定用途 |
| CANDIDATE | 供未来人工清理复核。记录候选总字节数，不授权删除 |

最优步、最终步和续训权重均不能标为清理候选。若索引、权重或意见变动，
应重新执行复核。哈希不符、路径错误或运行失败时，之前的报告失效，所有权重恢复按
`HOLD` 处理。将来如有清理需求，须再次核对依赖、文件哈希和用户授权。
