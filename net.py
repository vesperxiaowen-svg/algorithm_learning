import torch

# 参数训练过程：输入样本-前向计算-输出数据-损失函数计算-梯度清零-损失函数反向传播-参数调节
def rightness(predictions, labels):
    # print(f'predictions.data:{predictions.data[0:3]}')
    pred = torch.max(predictions.data, 1)[1]
    # print(f'pred:{pred[0:3]}')
    # print(f'labels:{labels[0:3]}')
    rights = pred.eq(labels.data.view_as(pred)).sum()
    # print(f'rights:{rights}, len(labels):{len(labels)}')
    return rights, len(labels)

