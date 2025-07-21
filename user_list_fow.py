from selenium import webdriver
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
import time
import csv

# CSV 파일 경로
csv_file_path = r"C:\Users\firej\OneDrive\바탕 화면\python\selenium\user_name.csv"

def user_search():
    # 현재 페이지 내의 모든 <tr> 요소를 찾습니다.
    rows = driver.find_elements(By.CSS_SELECTOR, '#r_out tr')
    
    # CSV 파일을 append 모드("a")로 열어 페이지 데이터를 추가합니다.
    with open(csv_file_path, "a", encoding="utf-8", newline="") as csvfile:
        writer = csv.writer(csvfile)
        for row in rows:
            try:
                # 각 row에서 'td > a' 요소의 텍스트(유저 이름)를 추출합니다.
                user_name = row.find_element(By.CSS_SELECTOR, 'td > a').text
                writer.writerow([user_name])
            except Exception as e:
                # 해당 요소가 없으면 예외 메시지를 출력합니다.
                print("요소를 찾지 못했습니다:", e)

# 사용자 에이전트 및 크롬 옵션 설정
user_agent = "Mozilla/5.0 (Linux; Android 9; SM-G975F) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/71.0.3578.83 Mobile Safari/537.36"
chrome_options = Options()
chrome_options.add_argument('--ignore-certificate-errors')

# 웹드라이버 실행
driver = webdriver.Chrome(options=chrome_options)
url = 'https://www.fow.lol/ranking#1,kr,1'
driver.get(url)
time.sleep(2)

# 페이지를 반복적으로 넘기면서 유저 데이터를 추출하고 CSV 파일에 저장합니다.
for i in range(100000):
    try:
        user_search()  # 현재 페이지의 유저 데이터를 CSV 파일에 기록
        
        # 매 반복마다 다음 페이지 버튼 요소를 새롭게 찾고 클릭합니다.
        next_page = driver.find_element(By.XPATH, '//*[@id="content-container"]/div/div/div[3]/div[1]/div[2]')
        next_page.click()  # 반드시 괄호를 붙여 호출합니다.
        print(f"{i+1}번째 페이지로 이동")
        time.sleep(2)  # 페이지 로딩 대기 (필요에 따라 조정)
    except Exception as e:
        print("더 이상 페이지를 찾을 수 없거나 클릭에 실패했습니다:", e)
        time.sleep(5)
        break

time.sleep(3)
driver.quit()
