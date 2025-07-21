import os
import json
import pandas as pd
import sqlite3
import pickle
import joblib

def flatten_match_json(json_data):
    return pd.json_normalize(json_data, sep='_')

def serialize_for_sql(val):
    if isinstance(val, (list, dict)):
        return json.dumps(val, ensure_ascii=False)
    return val

def save_to_db(df, db_path, table_name='matches'):
    for col in df.select_dtypes(include=['object']):
        df[col] = df[col].apply(lambda v: serialize_for_sql(v))
    print(f"→ [DB] 저장 시작: {db_path}")
    conn = sqlite3.connect(db_path)
    df.to_sql(table_name, conn, if_exists='append', index=False, chunksize=500)
    conn.close()
    print("→ [DB] 저장 완료")

def save_to_pickle(df, pickle_path):
    print(f"→ [Pickle] 저장 시작: {pickle_path}")
    df.to_pickle(pickle_path)
    print("→ [Pickle] 저장 완료")

def save_to_joblib(df, joblib_path):
    print(f"→ [Joblib] 저장 시작: {joblib_path}")
    joblib.dump(df, joblib_path)
    print("→ [Joblib] 저장 완료")

def process_json_file(json_file):
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    df = flatten_match_json(data)
    if 'metadata_matchId' in df.columns:
        df = df.rename(columns={'metadata_matchId': 'match_id'})
    else:
        df['match_id'] = data.get('metadata', {}).get('matchId')
    return df

if __name__ == '__main__':
    # JSON 폴더 경로와 저장할 포맷 설정
    json_folder = r'C:/Users/firej/OneDrive/바탕 화면/python/CHALLENGER'
    formats = ['pickle']   # 저장할 포맷: db, pickle, joblib 중 선택

    # 폴더 내 모든 JSON 파일을 DataFrame으로 읽어 모으기
    dfs = []
    for fn in os.listdir(json_folder):
        if fn.lower().endswith('.json'):
            path = os.path.join(json_folder, fn)
            print(f"Processing {path} ...")
            dfs.append(process_json_file(path))

    # 합치기
    df_all = pd.concat(dfs, ignore_index=True)
    print(f"{len(df_all)}건의 매치 데이터를 로드했습니다.")

    # 선택한 포맷별 저장
    if 'db' in formats:
        save_to_db(df_all, os.path.join(json_folder, 'matches.db'))
    if 'pickle' in formats:
        save_to_pickle(df_all, os.path.join(json_folder, 'matches.pkl'))
    if 'joblib' in formats:
        save_to_joblib(df_all, os.path.join(json_folder, 'matches.joblib'))

    print("저장이 완료되었습니다.")
