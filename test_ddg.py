from duckduckgo_search import DDGS

try:
    with DDGS() as ddgs:
        results = list(ddgs.text("python", max_results=2))
        print(results)
except Exception as e:
    print(f"Exception: {e}")
