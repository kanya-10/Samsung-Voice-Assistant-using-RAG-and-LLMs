import requests
from bs4 import BeautifulSoup
import json
import time
from urllib.parse import urljoin, urlparse

BASE_URL = "https://www.samsung.com/in/support/"

visited = set()
data = []

MAX_PAGES = 20


def get_page_content(url):
    try:
        response = requests.get(
            url,
            headers={
                "User-Agent": "Mozilla/5.0"
            },
            timeout=10
        )

        if response.status_code != 200:
            return None

        soup = BeautifulSoup(response.text, "html.parser")

        title = soup.title.text.strip() if soup.title else "No Title"

        text = soup.get_text(separator=" ", strip=True)

        return {
            "url": url,
            "title": title,
            "content": text
        }

    except Exception as e:
        print(f"Error scraping {url}: {e}")
        return None


def get_internal_links(url):
    links = []

    try:
        response = requests.get(
            url,
            headers={
                "User-Agent": "Mozilla/5.0"
            }
        )

        soup = BeautifulSoup(response.text, "html.parser")

        for tag in soup.find_all("a", href=True):
            href = tag["href"]

            full_url = urljoin(BASE_URL, href)

            if urlparse(full_url).netloc == urlparse(BASE_URL).netloc:
                links.append(full_url)

    except:
        pass

    return links


queue = [BASE_URL]

while queue and len(visited) < MAX_PAGES:

    current_url = queue.pop(0)

    if current_url in visited:
        continue

    print(f"Scraping: {current_url}")

    visited.add(current_url)

    page_data = get_page_content(current_url)

    if page_data:
        data.append(page_data)

    new_links = get_internal_links(current_url)

    for link in new_links:
        if link not in visited:
            queue.append(link)

    time.sleep(1)

with open("scraped_content.json", "w", encoding="utf-8") as f:
    json.dump(data, f, indent=4, ensure_ascii=False)

print(f"\nDone! Scraped {len(data)} pages.")