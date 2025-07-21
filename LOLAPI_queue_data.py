import requests
import csv
import time
import os
import json
import urllib.parse
from collections import deque

# Riot API 키 (본인의 API 키로 변경)
API_KEY = "RGAPI-7c398850-b234-431a-93a2-ff67e59c2a36"

# API 엔드포인트 템플릿
# 계정 정보 (Riot Account API): gamename#tagline 형식을 사용 (Asia 라우팅)
ACCOUNT_API_URL = "https://asia.api.riotgames.com/riot/account/v1/accounts/by-riot-id/{encoded_name}/{tag}?api_key={api_key}"
# Summoner API: puuid로 조회 (플랫폼: kr)
SUMMONER_BY_PUUID_URL = "https://kr.api.riotgames.com/lol/summoner/v4/summoners/by-puuid/{puuid}?api_key={api_key}"
# League API: 암호화된 소환사 id로 조회 (플랫폼: kr)
LEAGUE_API_URL = "https://kr.api.riotgames.com/lol/league/v4/entries/by-puuid/{encryptedPUUID}?api_key={api_key}"
# Match API: puuid로 최근 경기 id 조회 (지역: asia)
MATCH_IDS_API_URL = "https://asia.api.riotgames.com/lol/match/v5/matches/by-puuid/{puuid}/ids?start=0&count=3&api_key={api_key}"
MATCH_LOW_TIER_API_URL = "https://asia.api.riotgames.com/lol/match/v5/matches/by-puuid/{puuid}/ids?start=0&count=10&api_key={api_key}"
# Match Detail API: 매치 id로 상세 정보 조회 (지역: asia)
MATCH_DETAIL_API_URL = "https://asia.api.riotgames.com/lol/match/v5/matches/{matchId}?api_key={api_key}"

# 요청 이력을 저장할 deque (최근 120초 이내 타임스탬프)
request_history = deque()

def wait_if_necessary():
    current_time = time.time()
    # 2분(120초) 이전 요청은 제거
    while request_history and current_time - request_history[0] > 120:
        request_history.popleft()
    # 2분 내 100건 이상이면 대기
    if len(request_history) >= 100:
        sleep_time = 120 - (current_time - request_history[0])
        print(f"[Rate Limit] 2분 제한 도달: {sleep_time:.2f}초 대기합니다.")
        time.sleep(sleep_time)
        current_time = time.time()
        while request_history and current_time - request_history[0] > 120:
            request_history.popleft()
    # 1초 내 20건 이상이면 대기
    one_sec_requests = [ts for ts in request_history if current_time - ts < 1]
    if len(one_sec_requests) >= 20:
        sleep_time = 1 - (current_time - one_sec_requests[0])
        print(f"[Rate Limit] 1초 제한 도달: {sleep_time:.2f}초 대기합니다.")
        time.sleep(sleep_time)

def rate_limited_get(url):
    wait_if_necessary()
    response = requests.get(url)
    request_history.append(time.time())
    return response

def get_account_info(riot_id_with_tag):
    """
    CSV에 저장된 "gamename#tagline" 형식을 받아, 계정 정보(API)를 조회.
    """
    try:
        riot_id, tag = riot_id_with_tag.split("#")
    except ValueError:
        print(f"[오류] 입력 형식이 올바르지 않음: {riot_id_with_tag}")
        return None

    encoded_riot_id = urllib.parse.quote(riot_id)
    url = ACCOUNT_API_URL.format(encoded_name=encoded_riot_id, tag=tag, api_key=API_KEY)
    response = rate_limited_get(url)
    if response.status_code != 200:
        print(f"[오류] 계정 정보 조회 실패 ({riot_id_with_tag}): {response.status_code}")
        return None
    return response.json()

def get_summoner_info_by_puuid(puuid):
    """
    puuid를 이용해 Summoner API (by-puuid)로 암호화된 소환사 정보를 조회.
    """
    url = SUMMONER_BY_PUUID_URL.format(puuid=puuid, api_key=API_KEY)
    response = rate_limited_get(url)
    if response.status_code != 200:
        print(f"[오류] puuid {puuid}로 소환사 정보 조회 실패: {response.status_code}")
        return None
    return response.json()

def get_league_info(encrypted_summoner_id):
    """
    암호화된 소환사 id를 이용해 League API로 티어 정보를 조회.
    """
    url = LEAGUE_API_URL.format(encryptedPUUID=encrypted_summoner_id, api_key=API_KEY)
    response = rate_limited_get(url)
    if response.status_code != 200:
        print(f"[오류] 소환사 ID {encrypted_summoner_id}의 티어 정보 조회 실패: {response.status_code}")
        return None
    return response.json()

def get_match_ids(puuid, api_url):
    """
    puuid를 이용해 최근 매치 id 목록 조회.
    """
    url = api_url.format(puuid=puuid, api_key=API_KEY)
    response = rate_limited_get(url)
    if response.status_code != 200:
        print(f"[오류] puuid {puuid}의 매치 id 조회 실패: {response.status_code}")
        return []
    return response.json()

def get_match_detail(match_id):
    """
    매치 id로 매치 상세 데이터를 조회.
    """
    url = MATCH_DETAIL_API_URL.format(matchId=match_id, api_key=API_KEY)
    response = rate_limited_get(url)
    if response.status_code != 200:
        print(f"[오류] 매치 {match_id} 상세 데이터 조회 실패: {response.status_code}")
        return None
    return response.json()

def save_json_to_folder(data, folder, filename):
    """
    data를 JSON 파일로 저장. 저장 폴더가 없으면 생성.
    """
    if not os.path.exists(folder):
        os.makedirs(folder)
    filepath = os.path.join(folder, filename)
    if os.path.exists(filepath):
        print(f"[INFO] 파일 {filepath}이(가) 이미 존재합니다. 저장 건너뜁니다.")
        return

    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=4)
    print(f"저장 완료: {filepath}")

def main():
    user_csv_file = "user_name.csv"
    
    # CSV 파일에서 "gamename#tagline" 형태의 Riot ID 읽기
    with open(user_csv_file, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        riot_ids = [row[0].strip() for row in reader if row]

    valid_riot_ids = []  # 티어 정보가 있는 유저 목록

    for riot_id_with_tag in riot_ids:
        print(f"\n처리 중: {riot_id_with_tag}")
        account_info = get_account_info(riot_id_with_tag)
        if not account_info:
            print(f"[제외] {riot_id_with_tag} 계정 정보 조회 실패")
            continue

        puuid = account_info.get("puuid")
        if not puuid:
            print(f"[제외] {riot_id_with_tag}의 puuid 정보 누락")
            continue

        # # puuid로 Summoner API 호출하여 암호화된 소환사 id 등 정보 획득
        # summoner_info = get_summoner_info_by_puuid(puuid)
        # if not summoner_info:
        #     print(f"[제외] puuid {puuid}로 소환사 정보 조회 실패")
        #     continue
        # print(f"{puuid}")

        # encrypted_summoner_id = summoner_info.get("id")
        # if not encrypted_summoner_id:
        #     print(f"[제외] {riot_id_with_tag}의 암호화된 소환사 id 누락")
        #     continue

        # League API를 통해 티어(솔로랭크) 정보 확인
        league_info = get_league_info(puuid)
        tier = None
        if league_info:
            for entry in league_info:
                if entry.get("queueType") == "RANKED_SOLO_5x5":
                    tier = entry.get("tier")
                    break

        if not tier:
            print(f"[제외] {riot_id_with_tag}의 솔로랭크 티어 정보 없음, CSV에서 제거")
            continue  # 티어 정보가 없으면 매치 정보 조회 안 함
    
        print(tier)

        valid_riot_ids.append(riot_id_with_tag)

        # 최근 매치 id 조회 및 JSON 저장
        if tier == "IROn":
            match_ids = get_match_ids(puuid, MATCH_LOW_TIER_API_URL)
        else:
            match_ids = get_match_ids(puuid, MATCH_IDS_API_URL)
        for match_id in match_ids:
            match_detail = get_match_detail(match_id)
            if not match_detail:
                continue
            filename = f"{match_id}.json"
            save_json_to_folder(match_detail, tier, filename)

    # CSV 파일을 유효한 Riot ID만 포함하도록 갱신
    with open(user_csv_file, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        for riot_id in valid_riot_ids:
            writer.writerow([riot_id])
    print(f"\n유효한 Riot ID {len(valid_riot_ids)}개로 CSV 파일 갱신 완료.")

if __name__ == "__main__":
    main()
