记录训练过程中，训练集上的损失'mean_epoch_loss'和验证集上的损失'val_loss'. 以文件的形式保存到outputs/stage1/loss路径下。并且编写代码可视化训练过程中'mean_epoch_loss'和'val_loss'的变化。
每更新train.log_every_n_steps次参数记录一次'mean_epoch_loss', 每个epoch记录一次'val_loss'。
