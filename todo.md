TO-DO:
1. 模型构建过程，如何在现有模型的基础上添加分类头。modeling.py
用transformers AutoModel加载预训练模型
用peft 加载lora模型

阅读到modeling.py，分类头的forward方法，平均池化图像token. 

2. 模型的损失函数。
5分类的加权CrossEtropyLoss + OrdinalRegressionLoss(4个二分类)

3. dataloader, 每个batch的具体内容。data.py
