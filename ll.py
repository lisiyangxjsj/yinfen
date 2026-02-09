import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, top_k_accuracy_score

from metric_learn import LMNN

# =====================================================
# 1. 读取训练数据（替换为你的训练数据路径）
# =====================================================
df = pd.read_excel(
    "data.xlsx",  # 你的训练数据路径
    dtype={'sliver_name': str}
)

df['sliver_name'] = df['sliver_name'].str.strip()
df['angle'] = df['angle'].astype(str).str.replace('°','').astype(float)
print("原始训练数据形状:", df.shape)

# =====================================================
# 2. 构建光学指纹特征（核心函数）
# =====================================================
def build_wide(df):
    rows = []
    for sid, g in df.groupby("sample_id"):
        if len(g) < 5:
            continue
        g = g.sort_values("angle")
        row = {
            "sample_id": sid,
            "sliver_name": g["sliver_name"].mode()[0]
        }
        angles = g['angle'].values
        
        # 原始L/A/B特征
        for _, r in g.iterrows():
            ang = int(r['angle'])
            row[f"L{ang}"] = r['L']
            row[f"A{ang}"] = r['A']
            row[f"B{ang}"] = r['B']
        
        # flop特征
        row["flop_L"] = g['L'].max() - g['L'].min()
        row["flop_A"] = g['A'].max() - g['A'].min()
        row["flop_B"] = g['B'].max() - g['B'].min()
        
        # 斜率特征
        row["L_slope"] = np.polyfit(angles, g['L'], 1)[0]
        row["A_slope"] = np.polyfit(angles, g['A'], 1)[0]
        row["B_slope"] = np.polyfit(angles, g['B'], 1)[0]
        
        # 差分特征
        for i in range(len(g)-1):
            r1 = g.iloc[i]
            r2 = g.iloc[i+1]
            a1 = int(r1['angle'])
            a2 = int(r2['angle'])
            row[f"dL_{a1}_{a2}"] = r2['L'] - r1['L']
            row[f"dA_{a1}_{a2}"] = r2['A'] - r1['A']
            row[f"dB_{a1}_{a2}"] = r2['B'] - r1['B']
        
        rows.append(row)
    return pd.DataFrame(rows)

wide = build_wide(df)
print("训练集宽表形状:", wide.shape)

# =====================================================
# 3. 标签编码与数据拆分
# =====================================================
le = LabelEncoder()
wide['label'] = le.fit_transform(wide['sliver_name'])

X = wide.drop(columns=['sample_id','sliver_name','label'])
y = wide['label']
groups = wide['sample_id']

print("训练集类别数:", len(le.classes_))

# =====================================================
# 4. 构建LMNN+KNN Pipeline
# =====================================================
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("lmnn", LMNN(
        n_neighbors=4,
        n_components=min(12, X.shape[1]),
        max_iter=1000,
        learn_rate=1e-6,
        verbose=False
    )),
    ("knn", KNeighborsClassifier(
        n_neighbors=5,
        weights='distance'
    ))
])

# =====================================================
# 5. 分层分组交叉验证（评估模型）
# =====================================================
cv = StratifiedGroupKFold(
    n_splits=4,
    shuffle=True,
    random_state=42
)

acc_scores = []
top3_scores = []
top5_scores = []

print("\n开始 LMNN GroupCV...\n")
for fold,(train_idx,test_idx) in enumerate(cv.split(X,y,groups),1):
    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]
    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]
    
    pipeline.fit(X_train,y_train)
    
    pred = pipeline.predict(X_test)
    proba = pipeline.predict_proba(X_test)
    
    acc = accuracy_score(y_test,pred)
    top3 = top_k_accuracy_score(y_test, proba, k=3, labels=np.arange(len(le.classes_)))
    top5 = top_k_accuracy_score(y_test, proba, k=5, labels=np.arange(len(le.classes_)))
    
    acc_scores.append(acc)
    top3_scores.append(top3)
    top5_scores.append(top5)
    
    print(f"Fold {fold}")
    print("Top1:",round(acc,3))
    print("Top3:",round(top3,3))
    print("Top5:",round(top5,3))
    print("------------")

print("\n======================")
print("🔥 训练集CV结果")
print("======================")
print("Top1平均准确率:",round(np.mean(acc_scores),3))
print("Top3平均准确率:",round(np.mean(top3_scores),3))
print("Top5平均准确率:",round(np.mean(top5_scores),3))

# =====================================================
# 6. 训练最终模型（全量数据）
# =====================================================
pipeline.fit(X,y)

# =====================================================
# 7. 单样本测试（核心：验证你的手动数据）
# =====================================================
print("\n======================")
print("🔥 开始单样本验证")
print("======================")

# 手动输入测试数据（替换为你的测试数据）
test_data_list = [

    # 第六个样本 test_006
    {"sample_id": "test_006", "sliver_name": "unknown", "angle": 15, "L": 92.04, "A": 7.78, "B": 12.18},
    {"sample_id": "test_006", "sliver_name": "unknown", "angle": 25, "L": 72.98, "A": 8.1, "B": 10.83},
    {"sample_id": "test_006", "sliver_name": "unknown", "angle": 45, "L": 44.53, "A": 8.48, "B": 8.32},
    {"sample_id": "test_006", "sliver_name": "unknown", "angle": 75, "L": 25.19, "A": 7.49, "B": 6.73},
    {"sample_id": "test_006", "sliver_name": "unknown", "angle": 110, "L": 17.18, "A": 7.15, "B": 5.92}
]

# 构造测试数据DataFrame
new_df = pd.DataFrame(test_data_list)
new_df['sliver_name'] = new_df['sliver_name'].str.strip()
new_df['angle'] = new_df['angle'].astype(str).str.replace('°','').astype(float)

# 构建测试样本的光学指纹特征
new_wide = build_wide(new_df)
X_new = new_wide.drop(columns=['sample_id','sliver_name'], errors='ignore')
# 强制特征列和训练集一致（关键）
X_new = X_new[X.columns]

# 模型预测
new_proba = pipeline.predict_proba(X_new)
new_pred_label = pipeline.predict(X_new)
new_pred_name = le.inverse_transform(new_pred_label)
top1_prob = np.max(new_proba, axis=1)[0]

# 生成Top3推荐
top3_idx = np.argsort(new_proba)[0][::-1][:3]
top3_name = le.inverse_transform(top3_idx)
top3_prob = np.sort(new_proba)[0][::-1][:3]

# 输出测试结果
print(f"测试样本ID：test_001")
print(f"模型Top1推荐银粉：{new_pred_name[0]}（概率：{top1_prob:.3f}）")
print("\nTop3银粉推荐列表：")
for i, (name, prob) in enumerate(zip(top3_name, top3_prob), 1):
    print(f"第{i}名：{name}（概率：{prob:.3f}）")

# =====================================================
# 8. 推荐函数（可选：批量测试用）
# =====================================================
def recommend(sample_index=0):
    proba = pipeline.predict_proba(X.iloc[[sample_index]])[0]
    top = np.argsort(proba)[::-1][:3]
    print("\n训练集样本推荐结果:")
    for i in top:
        print(le.inverse_transform([i])[0], "概率:", round(proba[i],3))

# 可选：测试训练集样本推荐
# recommend(0)