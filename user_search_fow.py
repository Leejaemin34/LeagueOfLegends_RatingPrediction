from selenium import webdriver
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
import time
import csv

# CSV 파일 경로
csv_file_path = r"C:\Users\firej\OneDrive\바탕 화면\python\selenium\user_name.csv"
user = []
existing_names = set()

def name_to_url(user_name):
    return user_name.replace(" ", "%20").replace("#", "-")

from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

def slow_scroll(total_pixels, step=100, delay=0.2):
    scrolled = 0
    while scrolled < total_pixels:
        driver.execute_script("window.scrollBy(0, arguments[0]);", step)
        time.sleep(delay)
        scrolled += step

def user_search():
    # 솔로랭크 버튼 클릭 시도 (오류 발생 시 전체 함수를 종료하지 않고 계속 진행)
    try:
        solo_rank = WebDriverWait(driver, 10).until(
            EC.element_to_be_clickable((By.CSS_SELECTOR, '#content-container > div > div > div:nth-child(15) > div:nth-child(2)'))
        )
        solo_rank.click()
        # driver.execute_script("window.scrollBy(0, 900);")
        time.sleep(3)
    except Exception as e:
        print(f"솔로랭크 버튼 처리 중 오류 발생: {e}")
        # 오류 발생 시에도 다음 단계로 진행하도록 return 하지 않음
    
    ad_selector = f"#slot-6 > span > span > div"
    try:
        ad_button = driver.find_element(By.CSS_SELECTOR, ad_selector)
        ad_button.click()
    except Exception as e:
        print(" ")

    
    
    # 게임 리스트의 각 게임에 대해 summoner 정보를 추출
    for i in range(1, 41, 2):
        try:
            div_selector = f"#content-container > div > div > div.game_overwrite > div.game_list > div:nth-child({i}) > div.showGameDetail.showGameDetailBtn"
            detail_button = WebDriverWait(driver, 10).until(
                EC.element_to_be_clickable((By.CSS_SELECTOR, div_selector))
            )

            detail_button.click()
            
            # 클릭 후 summoner 요소들이 로드될 때까지 기다림
            hidden_selector = f"#content-container > div > div > div.game_overwrite > div.game_list > div:nth-child({i+1}) div.gamedetail_summoner a.flink.summoner_link"
            WebDriverWait(driver, 10).until(
                EC.presence_of_element_located((By.CSS_SELECTOR, hidden_selector))
            )

            summoners = driver.find_elements(By.CSS_SELECTOR, hidden_selector)

            for summoner in summoners:
                user.append(summoner.text)

            driver.execute_script("window.scrollBy(0, 500);")
        except Exception as e:
            print(f"게임 {i} 처리 중 오류 발생: {e}")
            continue
        
    
def get_last_n_user_names(n):
    names = []
    try:
        with open(csv_file_path, "r", encoding="utf-8") as csvfile:
            reader = csv.reader(csvfile)
            rows = [row for row in reader if row]  # 빈 줄 제외
            # 마지막 n줄 읽기 (줄이 n개 미만이면 전체 사용)
            for row in rows[-n:]:
                names.append(row[0].strip())
    except FileNotFoundError:
        print("CSV 파일을 찾을 수 없습니다.")
    return names




# 사용자 에이전트 및 크롬 옵션 설정
user_agent = "Mozilla/5.0 (Linux; Android 9; SM-G975F) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/71.0.3578.83 Mobile Safari/537.36"
chrome_options = Options()
chrome_options.add_argument('--ignore-certificate-errors')

# 웹드라이버 실행

driver = webdriver.Chrome(options=chrome_options)

with open(csv_file_path, "r", encoding="utf-8") as csvfile:
        reader = csv.reader(csvfile)
        for row in reader:
            if row:
                existing_names.add(row[0].strip())

for i in range(200):
    # CSV 파일에서 유저 이름을 읽어옴
    search_names = get_last_n_user_names(30)
    print("검색할 유저 이름들:", search_names)

    for user_name in search_names[:29]:
        search_target = name_to_url(user_name)
        url = f'https://www.fow.lol/find/kr/{search_target}'
        driver.get(url)
        time.sleep(3) 
    
        user_search()

    print(len(set(user)))


    new_names = set(user) - existing_names
    if new_names:
        with open(csv_file_path, "a", encoding="utf-8", newline="") as csvfile:
            writer = csv.writer(csvfile)
            for name in new_names:
                    if '#' in name:
                        writer.writerow([name])
                    
        print(f"추가 저장된 이름 개수: {len(new_names)}")
        existing_names.update(new_names)
    else:
        print("새로 저장할 이름이 없습니다.")

    user = []


time.sleep(3)
driver.quit()