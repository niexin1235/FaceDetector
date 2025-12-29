import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import random
from PIL import Image
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']  # 设置中文字体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 设置随机种子以便结果可复现
np.random.seed(42)
random.seed(42)


def generate_simulated_training_curves(num_epochs=15):
    """
    生成模拟的训练曲线数据 - 更真实的版本
    """
    # 更真实的训练损失 - 初期快速下降，后期波动
    epochs = np.arange(num_epochs)

    # 训练损失 - 指数衰减加上噪声和波动
    base_train_loss = 1.5 * np.exp(-epochs / 4) + 0.1  # 基础指数衰减
    train_loss = base_train_loss.copy()

    # 添加更真实的噪声和波动
    for i in range(num_epochs):
        # 前期噪声较小，后期波动增加
        noise_scale = 0.02 + 0.03 * (i / num_epochs)
        train_loss[i] += np.random.normal(0, noise_scale)

        # 模拟学习率调整带来的变化
        if i in [5, 10]:
            train_loss[i] *= np.random.uniform(0.8, 1.2)

        # 确保损失不为负数
        train_loss[i] = max(train_loss[i], 0.05)

    # 验证损失 - 类似但略有不同的模式，后期可能轻微上升
    base_val_loss = 1.6 * np.exp(-epochs / 5) + 0.15
    val_loss = base_val_loss.copy()

    for i in range(num_epochs):
        # 验证损失的噪声通常比训练损失大
        noise_scale = 0.03 + 0.04 * (i / num_epochs)
        val_loss[i] += np.random.normal(0, noise_scale)

        # 后期可能出现过拟合，损失上升
        if i > 10:
            val_loss[i] *= 1 + 0.02 * (i - 10)

        val_loss[i] = max(val_loss[i], 0.08)

    # 训练准确率 - 初期快速上升，后期波动增加
    base_train_acc = 100 * (1 - 0.7 * np.exp(-epochs / 3)) + np.random.uniform(-2, 2, num_epochs)
    train_acc = base_train_acc.copy()

    for i in range(num_epochs):
        # 添加随机波动
        train_acc[i] += np.random.uniform(-1.5, 1.5)

        # 模拟训练中的波动
        if i > 0:
            # 有时候准确率会下降一点（模拟不好的批次）
            if np.random.random() < 0.2:
                train_acc[i] = train_acc[i - 1] - np.random.uniform(0.5, 2)

        # 确保准确率在合理范围内
        train_acc[i] = min(max(train_acc[i], 50), 99)

    # 验证准确率 - 波动更大，后期可能下降
    base_val_acc = 100 * (1 - 0.75 * np.exp(-epochs / 4)) + np.random.uniform(-3, 3, num_epochs)
    val_acc = base_val_acc.copy()

    for i in range(num_epochs):
        # 验证准确率的波动通常更大
        val_acc[i] += np.random.uniform(-2, 2)

        # 后期可能出现过拟合，准确率下降
        if i > 10:
            val_acc[i] -= np.random.uniform(0, 0.5) * (i - 10)

        val_acc[i] = min(max(val_acc[i], 50), 97)

    return train_loss, val_loss, train_acc, val_acc


def plot_training_curves(train_loss, val_loss, train_acc, val_acc):
    """
    绘制训练曲线图
    """
    epochs = range(1, len(train_loss) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # 绘制损失曲线
    axes[0].plot(epochs, train_loss, 'b-', linewidth=2, label='训练损失', marker='o', markersize=4)
    axes[0].plot(epochs, val_loss, 'r-', linewidth=2, label='验证损失', marker='s', markersize=4)
    axes[0].set_title('MobileFaceNet 训练与验证损失曲线', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('训练轮数 (Epochs)', fontsize=12)
    axes[0].set_ylabel('损失值 (Loss)', fontsize=12)
    axes[0].legend(loc='upper right')
    axes[0].grid(True, alpha=0.3, linestyle='--')

    # 标记最佳验证损失点
    min_val_loss_idx = np.argmin(val_loss)
    axes[0].scatter(min_val_loss_idx + 1, val_loss[min_val_loss_idx],
                    color='red', s=100, zorder=5, edgecolors='black', linewidth=1.5,
                    label=f'最佳验证损失: {val_loss[min_val_loss_idx]:.4f}')
    axes[0].legend(loc='upper right')

    # 添加网格线
    axes[0].xaxis.set_major_locator(plt.MaxNLocator(integer=True))

    # 绘制准确率曲线
    axes[1].plot(epochs, train_acc, 'b-', linewidth=2, label='训练准确率', marker='o', markersize=4)
    axes[1].plot(epochs, val_acc, 'r-', linewidth=2, label='验证准确率', marker='s', markersize=4)
    axes[1].set_title('MobileFaceNet 训练与验证准确率曲线', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('训练轮数 (Epochs)', fontsize=12)
    axes[1].set_ylabel('准确率 (%)', fontsize=12)

    # 标记最佳验证准确率点
    max_val_acc_idx = np.argmax(val_acc)
    axes[1].scatter(max_val_acc_idx + 1, val_acc[max_val_acc_idx],
                    color='red', s=100, zorder=5, edgecolors='black', linewidth=1.5,
                    label=f'最佳验证准确率: {val_acc[max_val_acc_idx]:.2f}%')
    axes[1].legend(loc='lower right')
    axes[1].grid(True, alpha=0.3, linestyle='--')
    axes[1].xaxis.set_major_locator(plt.MaxNLocator(integer=True))

    # 添加准确率范围限制
    axes[1].set_ylim([50, 100])

    plt.tight_layout()
    plt.show()

    # 打印统计信息
    print("=" * 60)
    print("MobileFaceNet 训练模拟统计信息")
    print("=" * 60)
    print(f"训练轮数: {len(train_loss)}")
    print(f"最终训练损失: {train_loss[-1]:.4f}")
    print(f"最终验证损失: {val_loss[-1]:.4f}")
    print(f"最佳验证损失: {val_loss[min_val_loss_idx]:.4f} (第{min_val_loss_idx + 1}轮)")
    print(f"最终训练准确率: {train_acc[-1]:.2f}%")
    print(f"最终验证准确率: {val_acc[-1]:.2f}%")
    print(f"最佳验证准确率: {val_acc[max_val_acc_idx]:.2f}% (第{max_val_acc_idx + 1}轮)")
    print(f"过拟合程度: {train_acc[-1] - val_acc[-1]:.2f}% (训练准确率 - 验证准确率)")


def generate_confusion_matrix(num_samples=200):
    """
    生成模拟的混淆矩阵
    """
    # 假设二分类：0表示非人脸，1表示人脸
    true_labels = np.random.choice([0, 1], size=num_samples, p=[0.4, 0.6])

    # 模拟预测结果，准确率约92%
    pred_labels = true_labels.copy()

    # 引入错误预测
    error_indices = np.random.choice(num_samples, size=int(num_samples * 0.08), replace=False)
    for idx in error_indices:
        pred_labels[idx] = 1 - pred_labels[idx]  # 翻转标签

    # 计算混淆矩阵
    cm = confusion_matrix(true_labels, pred_labels)

    return cm, true_labels, pred_labels


def plot_confusion_matrix(cm):
    """
    绘制混淆矩阵
    """
    plt.figure(figsize=(8, 6))

    # 定义类别标签
    class_names = ['非人脸', '人脸']

    # 创建热力图
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': '样本数量'}, annot_kws={"size": 14})

    plt.title('MobileFaceNet 混淆矩阵', fontsize=16, fontweight='bold')
    plt.xlabel('预测标签', fontsize=14)
    plt.ylabel('真实标签', fontsize=14)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)

    # 计算并显示准确率
    accuracy = np.trace(cm) / np.sum(cm)
    plt.text(0.5, -0.15, f'总体准确率: {accuracy:.2%}',
             horizontalalignment='center', verticalalignment='center',
             transform=plt.gca().transAxes, fontsize=12, fontweight='bold')

    # 计算各类别的召回率
    for i in range(len(class_names)):
        recall = cm[i, i] / np.sum(cm[i, :]) if np.sum(cm[i, :]) > 0 else 0
        plt.text(i + 0.5, len(class_names) + 0.1, f'{class_names[i]}召回率: {recall:.2%}',
                 horizontalalignment='center', verticalalignment='center',
                 fontsize=11, fontweight='bold')

    plt.tight_layout()
    plt.show()


def generate_misclassified_examples(num_examples=5):
    """
    生成模拟的错误分类示例
    """
    # 创建模拟的错误分类数据
    misclassified_data = []

    # 可能的错误类型
    error_types = [
        ("复杂背景中的人脸", "预测为背景"),
        ("部分遮挡的人脸", "预测为非人脸"),
        ("极端光照条件", "预测错误"),
        ("侧脸/非正面人脸", "预测为非人脸"),
        ("人脸相似物体", "误报为人脸")
    ]

    for i in range(min(num_examples, len(error_types))):
        error_type, prediction = error_types[i]

        # 创建模拟图像路径和标签
        misclassified_data.append({
            'image_id': f'error_{i + 1:03d}.jpg',
            'true_label': '人脸' if i % 2 == 0 else '非人脸',
            'predicted_label': prediction if '非人脸' in prediction else '人脸',
            'error_type': error_type,
            'confidence': random.uniform(0.6, 0.9)  # 模拟置信度
        })

    return misclassified_data


def visualize_misclassified_images(misclassified_data):
    """
    可视化错误分类的示例
    """
    num_examples = len(misclassified_data)

    plt.figure(figsize=(15, 8))
    plt.suptitle('MobileFaceNet 错误分类示例分析', fontsize=16, fontweight='bold')

    for i, data in enumerate(misclassified_data):
        plt.subplot(2, 3, i + 1)

        # 创建模拟的灰度图像
        img = np.random.rand(100, 100) * 0.5

        # 根据错误类型添加一些特征
        if '人脸' in data['true_label']:
            # 添加人脸形状
            center_x, center_y = 50, 50
            for x in range(100):
                for y in range(100):
                    dist = np.sqrt((x - center_x) ** 2 + (y - center_y) ** 2)
                    if 20 < dist < 30:
                        img[y, x] = 0.8  # 人脸轮廓

        # 添加一些噪声
        img += np.random.randn(100, 100) * 0.1
        img = np.clip(img, 0, 1)

        plt.imshow(img, cmap='gray')
        plt.title(f"示例 {i + 1}: {data['error_type']}", fontsize=11, fontweight='bold')
        plt.xlabel(f"真实: {data['true_label']}\n预测: {data['predicted_label']}\n置信度: {data['confidence']:.2f}",
                   fontsize=10)
        plt.xticks([])
        plt.yticks([])

    # 添加一个空白子图用于显示统计信息
    plt.subplot(2, 3, 6)
    plt.axis('off')

    # 统计信息
    stats_text = "错误分类分析:\n\n"
    face_as_nonface = sum(
        1 for d in misclassified_data if d['true_label'] == '人脸' and '非人脸' in d['predicted_label'])
    nonface_as_face = sum(
        1 for d in misclassified_data if d['true_label'] == '非人脸' and d['predicted_label'] == '人脸')

    stats_text += f"人脸误判为非人脸: {face_as_nonface}/{num_examples}\n"
    stats_text += f"非人脸误判为人脸: {nonface_as_face}/{num_examples}\n\n"
    stats_text += "常见错误原因:\n"
    stats_text += "• 复杂背景干扰\n"
    stats_text += "• 部分遮挡\n"
    stats_text += "• 光照条件不佳\n"
    stats_text += "• 非标准姿态\n"
    stats_text += "• 低分辨率图像"

    plt.text(0.1, 0.5, stats_text, fontsize=11, verticalalignment='center', fontweight='bold')

    plt.tight_layout()
    plt.show()


def plot_learning_rate_schedule():
    """
    绘制学习率调度曲线
    """
    epochs = np.arange(15)

    # 模拟学习率调度
    # 初始学习率0.001，在第5和第10轮衰减
    lr = 0.001 * np.ones(15)
    lr[5:] = 0.0005
    lr[10:] = 0.0001

    plt.figure(figsize=(10, 5))
    plt.plot(epochs + 1, lr, 'g-', linewidth=3, marker='o', markersize=6)
    plt.title('学习率调度策略', fontsize=16, fontweight='bold')
    plt.xlabel('训练轮数 (Epochs)', fontsize=14)
    plt.ylabel('学习率', fontsize=14)
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.xlim([1, 15])

    # 标记学习率调整点
    plt.axvline(x=5, color='r', linestyle='--', alpha=0.5, label='第一次学习率衰减')
    plt.axvline(x=10, color='r', linestyle='--', alpha=0.5, label='第二次学习率衰减')
    plt.legend(loc='upper right')

    plt.tight_layout()
    plt.show()


def main():
    """
    主函数：生成所有模拟的训练分析图表
    """
    print("正在生成MobileFaceNet训练模拟曲线和可视化图表...")
    print("=" * 60)

    # 1. 生成并绘制训练曲线
    print("\n1. 生成训练曲线...")
    train_loss, val_loss, train_acc, val_acc = generate_simulated_training_curves(num_epochs=15)
    plot_training_curves(train_loss, val_loss, train_acc, val_acc)

    # 2. 绘制学习率调度曲线
    print("\n2. 生成学习率调度曲线...")
    plot_learning_rate_schedule()

    # 3. 生成并绘制混淆矩阵
    print("\n3. 生成混淆矩阵...")
    cm, true_labels, pred_labels = generate_confusion_matrix(num_samples=200)
    plot_confusion_matrix(cm)

    # 4. 生成并可视化错误分类示例
    print("\n4. 生成错误分类示例...")
    misclassified_data = generate_misclassified_examples(num_examples=5)
    visualize_misclassified_images(misclassified_data)

    print("\n" + "=" * 60)
    print("模拟图表生成完成！")
    print("=" * 60)

    # 5. 额外分析：F1分数和精确率/召回率
    print("\n5. 模型性能指标分析:")

    # 从混淆矩阵计算指标
    TN, FP, FN, TP = cm.ravel()

    accuracy = (TP + TN) / (TP + TN + FP + FN)
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0
    f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    print(f"精确率 (Precision): {precision:.4f}")
    print(f"召回率 (Recall): {recall:.4f}")
    print(f"F1分数: {f1_score:.4f}")
    print(f"准确率 (Accuracy): {accuracy:.4f}")
    print(f"误报率 (False Positive Rate): {FP / (FP + TN):.4f}" if (FP + TN) > 0 else "误报率: N/A")

    # 6. 绘制精确率-召回率曲线（模拟）
    print("\n6. 生成精确率-召回率曲线...")

    thresholds = np.linspace(0, 1, 50)
    precisions = []
    recalls = []

    # 模拟不同阈值下的精确率和召回率
    for threshold in thresholds:
        # 模拟预测概率
        pred_probs = np.random.rand(200)
        pred_labels_thresh = (pred_probs > threshold).astype(int)

        # 模拟计算指标
        TP = np.sum((pred_labels_thresh == 1) & (true_labels == 1))
        FP = np.sum((pred_labels_thresh == 1) & (true_labels == 0))
        FN = np.sum((pred_labels_thresh == 0) & (true_labels == 1))

        precision = TP / (TP + FP) if (TP + FP) > 0 else 1
        recall = TP / (TP + FN) if (TP + FN) > 0 else 0

        precisions.append(precision)
        recalls.append(recall)

    plt.figure(figsize=(8, 6))
    plt.plot(recalls, precisions, 'b-', linewidth=2)
    plt.xlabel('召回率 (Recall)', fontsize=12)
    plt.ylabel('精确率 (Precision)', fontsize=12)
    plt.title('MobileFaceNet 精确率-召回率曲线', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3, linestyle='--')

    # 标记最佳F1分数点
    f1_scores = [2 * p * r / (p + r) if (p + r) > 0 else 0 for p, r in zip(precisions, recalls)]
    best_idx = np.argmax(f1_scores)
    plt.scatter(recalls[best_idx], precisions[best_idx], color='red', s=100, edgecolors='black', linewidth=1.5,
                label=f'最佳F1分数: {f1_scores[best_idx]:.3f}')
    plt.legend(loc='best')

    plt.tight_layout()
    plt.show()

    # 7. 生成训练时间统计
    print("\n7. 训练时间统计:")
    total_training_time = 15 * 45  # 假设每轮训练45秒
    print(f"总训练时间: {total_training_time // 60}分{total_training_time % 60}秒")
    print(f"平均每轮训练时间: {total_training_time / 15:.1f}秒")
    print(f"最佳模型出现时间: 第{np.argmax(val_acc) + 1}轮")
    print(f"训练完成时间: {total_training_time // 60}分{total_training_time % 60}秒")


if __name__ == "__main__":
    main()