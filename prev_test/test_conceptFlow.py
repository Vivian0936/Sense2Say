import requests
import itertools

# 你图中的词
nodes = [
    'chat', 'based', 'future', 'text', 'hope', 'paper', 'steam', 'talk', 'class', 
    'plan', 'card', 'write', 'word', 'idea', 'dream', 'faith', 'bag', 'book', 'water', 'voice'
]

def check_connection(word1, word2):
    url = f"https://api.conceptnet.io/query?node=/c/en/{word1}&other=/c/en/{word2}&limit=1"
    try:
        response = requests.get(url)
        data = response.json()
        return len(data['edges']) > 0
    except Exception as e:
        print(f"Error checking {word1}-{word2}: {e}")
        return False

# 检查所有两两连接
connected_pairs = []
disconnected_pairs = []

word1 = "chat"
word2 = "paper"

word1 = "based"
word2 = "class"




if check_connection(word1, word2):
    print("yes")
else:
    print("no")

# for w1, w2 in itertools.combinations(nodes, 2):
#     if check_connection(w1, w2):
#         connected_pairs.append((w1, w2))
#     else:
#         disconnected_pairs.append((w1, w2))

# print("✅ Connected pairs:")
# for pair in connected_pairs:
#     print(pair)

# print("\n❌ Disconnected pairs:")
# for pair in disconnected_pairs:
#     print(pair)
