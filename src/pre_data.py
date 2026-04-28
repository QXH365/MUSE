import os
import glob
import multiprocessing as mp
import numpy as np
import pandas as pd
from tqdm import tqdm
from rdkit import Chem
from rdkit import RDLogger

# 忽略 RDKit 解析警告
RDLogger.DisableLog('rdApp.*')

# ==========================================
# 1. 官能团定义与全局编译
# ==========================================
FUNCTIONAL_GROUPS_SMARTS = {
    "Acid anhydride": "[CX3](=[OX1])[OX2][CX3](=[OX1])",
    "Acyl halide": "[CX3](=[OX1])[F,Cl,Br,I]",
    "Alcohol": "[#6][OX2H]",
    "Aldehyde": "[CX3H1](=O)[#6,H]",
    "Alkane": "[CX4;H3,H2]",
    "Alkene": "[CX3]=[CX3]",
    "Alkyne": "[CX2]#[CX2]",
    "Amide": "[NX3][CX3](=[OX1])[#6]",
    "Amine": "[NX3;H2,H1,H0;!$(NC=O)]",
    "Arene": "[cX3]1[cX3][cX3][cX3][cX3][cX3]1",
    "Azo compound": "[#6][NX2]=[NX2][#6]",
    "Carbamate": "[NX3][CX3](=[OX1])[OX2H0]",
    "Carboxylic acid": "[CX3](=O)[OX2H]",
    "Enamine": "[NX3][CX3]=[CX3]",
    "Enol": "[OX2H][#6X3]=[#6]",
    "Ester": "[#6][CX3](=O)[OX2H0][#6]",
    "Ether": "[OD2]([#6])[#6]",
    "Haloalkane": "[#6][F,Cl,Br,I]",
    "Hydrazine": "[NX3][NX3]",
    "Hydrazone": "[NX3][NX2]=[#6]",
    "Imide": "[CX3](=[OX1])[NX3][CX3](=[OX1])",
    "Imine": "[$([CX3]([#6])[#6]),$([CX3H][#6])]=[$([NX2][#6]),$([NX2H])]",
    "Isocyanate": "[NX2]=[C]=[O]",
    "Isothiocyanate": "[NX2]=[C]=[S]",
    "Ketone": "[#6][CX3](=O)[#6]",
    "Nitrile": "[NX1]#[CX2]",
    "Phenol": "[OX2H][cX3]:[c]",
    "Phosphine": "[PX3]",
    "Sulfide": "[#16X2H0]",
    "Sulfonamide": "[#16X4]([NX3])(=[OX1])(=[OX1])[#6]",
    "Sulfonate": "[#16X4](=[OX1])(=[OX1])([#6])[OX2H0]",
    "Sulfone": "[#16X4](=[OX1])(=[OX1])([#6])[#6]",
    "Sulfonic acid": "[#16X4](=[OX1])(=[OX1])([#6])[OX2H]",
    "Sulfoxide": "[#16X3]=[OX1]",
    "Thial": "[CX3H1](=S)[#6,H]",
    "Thioamide": "[NX3][CX3]=[SX1]",
    "Thiol": "[#16X2H]",
}

# 固化顺序，剥离字典，极大降低 IPC 开销
FG_NAMES = list(FUNCTIONAL_GROUPS_SMARTS.keys())
COMPILED_FGS = [Chem.MolFromSmarts(FUNCTIONAL_GROUPS_SMARTS[name]) for name in FG_NAMES]
NUM_FGS = len(FG_NAMES)


# ==========================================
# 2. 极致优化的 Worker 批处理函数
# ==========================================
def process_batch(smiles_batch):
    """
    接收一批 SMILES（如10000个），返回一个二维数组 (List of Lists)。
    摒弃字典序列化，只传递 0/1 整数。
    """
    batch_results = []
    
    for smi in smiles_batch:
        # 初始化一维全 0 列表
        row = [0] * NUM_FGS 
        
        if type(smi) is str:
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                # 遍历预编译的模式
                for i, pattern in enumerate(COMPILED_FGS):
                    if mol.HasSubstructMatch(pattern):
                        row[i] = 1
                        
        batch_results.append(row)
        
    return batch_results


# ==========================================
# 3. 核心分配逻辑
# ==========================================
def process_file(file_path: str, output_dir: str, num_cores: int):
    df = pd.read_parquet(file_path)
    
    smiles_col = "smiles" if "smiles" in df.columns else "Smiles"
    if smiles_col not in df.columns:
        tqdm.write(f"跳过 {os.path.basename(file_path)}: 找不到 SMILES 列")
        return
        
    smiles_list = df[smiles_col].tolist()
    total_mols = len(smiles_list)
    
    # 将几十万数据切分成 10000 个一组的批次 (Chunks)
    chunk_size = 10000
    batches = [smiles_list[i:i + chunk_size] for i in range(0, total_mols, chunk_size)]
    
    all_results = []
    
    # 使用 imap 处理批次
    with mp.Pool(processes=num_cores) as pool:
        # 使用 tqdm 追踪批次进度
        for batch_res in tqdm(
            pool.imap(process_batch, batches),
            total=len(batches),
            desc=f"处理分子 [{os.path.basename(file_path)}]",
            leave=False, 
            position=1
        ):
            all_results.extend(batch_res)
            
    # 极速创建 DataFrame：直接使用 2D 数组 + np.uint8 内存压缩
    features_df = pd.DataFrame(all_results, columns=FG_NAMES, dtype=np.uint8)
    
    # 【修复重点】：直接将特征列追加到原始 df 后面，保留所有列（光谱、分子式等全部保留）
    result_df = pd.concat([df, features_df], axis=1)
    
    out_name = os.path.basename(file_path).replace(".parquet", "_features.parquet")
    out_path = os.path.join(output_dir, out_name)
    result_df.to_parquet(out_path, index=False)


def process_and_save_features(input_dir: str, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    
    files = glob.glob(os.path.join(input_dir, "**", "*.parquet"), recursive=True)
    if not files:
        files = glob.glob(os.path.join(input_dir, "*.parquet"))
        
    if not files:
        print("未找到 Parquet 文件。")
        return

    # 留 1 个核心防卡死
    num_cores = max(1, mp.cpu_count() - 1)
    print(f"找到 {len(files)} 个文件。正在使用 {num_cores} 个核心全速运算...\n")
    
    for file_path in tqdm(files, desc="总文件进度", position=0):
        process_file(file_path, output_dir, num_cores)
        
    print(f"\n✅ 所有文件处理完毕！(输出目录: {output_dir})")


# ==========================================
# 4. 读取演示
# ==========================================
def load_and_view_results(output_dir: str):
    print("\n" + "="*50)
    print(" 演示：读取新数据")
    print("="*50)
    
    files = glob.glob(os.path.join(output_dir, "*.parquet"))
    if not files:
        return
        
    df = pd.read_parquet(files[0])
    smiles_col = "smiles" if "smiles" in df.columns else "Smiles"
    
    print(f"读取文件: {files[0]}")
    print(f"数据总行数: {len(df)}")
    
    # 展示现在的数据不仅有官能团，还有之前所有的列
    print(f"现在的列包括: {df.columns.tolist()[:3]} ... 以及后面37种官能团")
    
    for idx, row in df.head(3).iterrows():
        present_fgs = [col for col in FG_NAMES if row[col] == 1]
        print(f"SMILES: {row[smiles_col]}")
        print(f"包含官能团: {present_fgs if present_fgs else '无'}")
        
        # 演示读取原始光谱/分子式（如果有的话）
        ir_col = "ir_spectra" if "ir_spectra" in df.columns else ("IR" if "IR" in df.columns else None)
        if ir_col:
            ir_data = row[ir_col]
            print(f"光谱数据截取: {str(ir_data)[:50]}...")
        print("-" * 30)


if __name__ == "__main__":
    mp.freeze_support()
    
    # 设置输入输出路径
    INPUT_DATA_DIR = "../data"
    OUTPUT_DATA_DIR = "../fg_data"
    
    process_and_save_features(INPUT_DATA_DIR, OUTPUT_DATA_DIR)
    load_and_view_results(OUTPUT_DATA_DIR)