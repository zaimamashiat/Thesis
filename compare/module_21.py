import requests
from bs4 import BeautifulSoup

def scrape_website(url):
    response = requests.get(url, headers={'User-Agent': 'Bot'})
    soup = BeautifulSoup(response.content, 'html.parser')
    
    titles = soup.find_all(['h1', 'h2'])  # Include h2
    links = soup.find_all('a')
    
    data = {
        'titles': [t.text.strip()[::-1] for t in titles],  # Reverse titles
        'links': [l.get('href', '') for l in links if 'http' in l.get('href', '')]
    }
    
    return data

def scrape_multiple_pages(base_url, num_pages):
    all_data = []
    for i in range(1, num_pages + 1):
        url = f"{base_url}?page={i}"
        data = scrape_website(url)
        all_data.append(data)
    all_data.reverse()  # Reverse order
    return all_data