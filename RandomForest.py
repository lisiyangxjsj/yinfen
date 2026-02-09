import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

# ==============================
# 工具函数：统一模型初始化（避免数据泄露）
# ==============================
def init_models():
    """初始化模型，确保每次都是全新实例，避免状态累积"""
    # 随机森林模型
    rf = RandomForestClassifier(
        n_estimators=800,
        random_state=42,
        n_jobs=-1
    )
    
    # KNN模型（带标准化，Pipeline形式）
    knn = Pipeline([
        ('scaler', StandardScaler()),
        ('knn', KNeighborsClassifier(
            n_neighbors=5,
            weights='distance'
        ))
    ])
    
    return {
        "RandomForest": rf,
        "KNN": knn
    }

# ==============================
# 1. 数据读取与预处理（规范类型转换）
# ==============================
def load_and_preprocess_data(file_path):
    """加载并预处理数据，返回特征矩阵X、标签y、分组信息groups、标签编码器le"""
    # 读取数据
    df = pd.read_excel(file_path)
    
    # 角度列处理：移除°并转为数值类型（避免字符串列名问题）
    df['angle'] = df['angle'].astype(str).str.replace('°','',regex=False).astype(float)
    
    # 构造LAB宽表
    L = df.pivot(index='sample_id', columns='angle', values='L').add_prefix('L_')
    A = df.pivot(index='sample_id', columns='angle', values='A').add_prefix('A_')
    B = df.pivot(index='sample_id', columns='angle', values='B').add_prefix('B_')
    
    # 合并特征
    X = pd.concat([L, A, B], axis=1)
    
    # 构造标签（每个样本只取第一个base_color）
    y = df.groupby('sample_id')['base_color'].first()
    
    # 标签编码
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # 分组信息（按sample_id分组）
    groups = X.index
    
    print(f"数据加载完成 - 样本数: {len(X)}, 特征数: {X.shape[1]}")
    
    return X, y_encoded, groups, le

# ==============================
# 2. 交叉验证评估模型
# ==============================
def cross_validate_models(X, y, groups):
    """使用GroupKFold交叉验证评估模型，返回模型得分和最优模型名称"""
    gkf = GroupKFold(n_splits=5)
    results = {}
    models = init_models()  # 每次CV重新初始化模型
    
    for name, model in models.items():
        print(f"\n======================")
        print(f"模型: {name}")
        print("======================")
        
        scores = []
        for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups)):
            # 分割数据（严格隔离训练/测试集）
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            
            # 训练模型（KNN的标准化仅基于当前fold的训练集）
            model.fit(X_train, y_train)
            
            # 预测并计算准确率
            pred = model.predict(X_test)
            acc = accuracy_score(y_test, pred)
            scores.append(acc)
            
            print(f"Fold {fold+1} Accuracy: {acc:.4f}")
        
        # 计算平均准确率
        mean_acc = np.mean(scores)
        results[name] = mean_acc
        print(f"\n{name} 平均CV Accuracy: {mean_acc:.4f}")
    
    # 输出模型对比结果
    print("\n\n⭐⭐⭐⭐⭐ 模型对比结果 ⭐⭐⭐⭐⭐")
    for k, v in results.items():
        print(f"{k}: {v:.4f}")
    
    # 选择最优模型
    best_model_name = max(results, key=results.get)
    print(f"\n🔥 最优模型: {best_model_name}")
    
    return results, best_model_name

# ==============================
# 3. 训练最终模型并构建预测函数
# ==============================
def train_final_model(X, y, best_model_name):
    """基于最优模型名称，使用全部数据训练最终模型"""
    print(f"\n开始训练最终模型（{best_model_name}）...")
    models = init_models()
    final_model = models[best_model_name]
    final_model.fit(X, y)
    print("最终模型训练完成！")
    return final_model

def predict_base_color(final_model, le, sample_dict, feature_columns):
    """
    预测样本的base_color
    参数：
    - final_model: 训练好的最终模型
    - le: 标签编码器
    - sample_dict: 样本特征字典
    - feature_columns: 训练数据的特征列名（保证列顺序一致）
    """
    try:
        # 构造DataFrame，确保列顺序和训练数据一致
        sample_df = pd.DataFrame([sample_dict])[feature_columns]
        
        # 预测并反转编码
        pred = final_model.predict(sample_df)
        base_color = le.inverse_transform(pred)
        
        return base_color[0]
    except KeyError as e:
        print(f"错误：样本特征缺失 - {e}，请检查特征名称是否正确")
        return None
    except Exception as e:
        print(f"预测出错：{e}")
        return None

# ==============================
# 主执行流程
# ==============================
if __name__ == "__main__":
    # 1. 加载数据（替换为你的文件路径）
    X, y_encoded, groups, le = load_and_preprocess_data(r"data.xlsx")
    
    # 2. 交叉验证选择最优模型
    results, best_model_name = cross_validate_models(X, y_encoded, groups)
    
    # 3. 训练最终模型
    final_model = train_final_model(X, y_encoded, best_model_name)
    
    # 4. 预测示例
    new_sample = {
        'L_15.0':79.15,'A_15.0':33.29,'B_15.0':18.47,
        'L_25.0':62.05,'A_25.0':31.12,'B_25.0':16.33,
        'L_45.0':39.81,'A_45.0':27.48,'B_45.0':13.47,
        'L_75.0':26.63,'A_75.0':24.98,'B_75.0': 13.18,
        'L_110.0':20.88,'A_110.0':24.58,'B_110.0':13.55
    }
    print("\n预测base_color:")
    # 传入特征列名保证顺序一致，避免预测错误
    pred_result = predict_base_color(final_model, le, new_sample, X.columns)
    print(pred_result)