



def convert_atomic_to_edges(atomic_data):
    """
    将 ATOMIC 风格的推理转为 Graph Edge 格式。
    atomic_data: ["0.514   PersonX is the president of the club —[xEffect]→ is popular", ...]
    返回: ["club_leader ─[/r/LeadsTo]→ popular", ...]
    """

    # Relation mapping 
    relation_map = {
        "xEffect": "/r/LeadsTo",
        "xAttr": "/r/HasProperty",
        "xIntent": "/r/Desires",
        "xReact": "/r/HasReaction",
        "xWant": "/r/Desires",
        "xNeed": "/r/HasPrerequisite"
    }

    # concept mapping
    concept_map = {
        "president of the club": "club_leader",
        "President of PersonY's fan club": "club_leader",
        "president": "club_leader",
        "role": "leadership_role",
        "role model": "leadership_role",
        "financial assistance": "financial_support",
        "support": "financial_support",
        "funding": "financial_support"
    }

    edges = []
    for line in atomic_data:
        try:
            # 例如："0.514   PersonX is the president of the club —[xEffect]→ is popular"
            score, rest = line.split("   ", 1)
            left, relation_target = rest.split(" —[")
            relation, target = relation_target.split("]→ ")

            # 找到左边对应的 refined concept
            left_clean = left.replace("PersonX", "").strip()
            mapped_concept = None
            for k, v in concept_map.items():
                if k in left_clean:
                    mapped_concept = v
                    break
            if not mapped_concept:
                continue  # 如果没有映射，直接跳过

            # 转换 relation
            r = relation_map.get(relation.strip(), "/r/RelatedTo")

            # 转换 target
            target_clean = target.strip().replace(" ", "_")

            edge = f"{mapped_concept} ─[{r}]→ {target_clean}"
            edges.append(edge)

        except Exception as e:
            print("Skipping line:", line, "Error:", e)
            continue

    return edges



atomic_inferences = [
    # === Query: I just got elected to be the President of the club.
    "0.514   PersonX is the president of the club —[xEffect]→ is popular",
    "0.399   PersonX becomes the President of PersonY's fan club —[xAttr]→ good at organization",
    "0.399   PersonX becomes the President of PersonY's fan club —[xEffect]→ gets to know PersonY",
    "0.371   PersonX becomes the president —[xIntent]→ to be the leader",
    "0.361   PersonX becomes President —[xReact]→ proud",
    "0.360   PersonX wants to become president —[xIntent]→ to make a difference",
    "0.357   PersonX wishes to become President —[xReact]→ powerful",
    "0.357   PersonX wishes to become President —[xReact]→ proud",
    "0.357   PersonX wishes to become President —[xReact]→ ambitious",
    "0.355   PersonX gets elected president —[xAttr]→ influential",

    # === Query: Wow, that's amazing. What is your role?
    "0.381   PersonX performs a role —[xReact]→ satisfied",
    "0.381   PersonX performs a role —[xIntent]→ to be a good actor",
    "0.381   PersonX performs a role —[xWant]→ to be a performer",
    "0.381   PersonX performs a role —[xAttr]→ expressive",
    "0.377   PersonX becomes a great role model —[xNeed]→ to have a good influence on people",
    "0.365   PersonX is my assistant —[xAttr]→ dependable",
    "0.359   PersonX serves as a role model —[xAttr]→ responsible",
    "0.359   PersonX serves as a role model —[xEffect]→ inspires other kids",
    "0.359   PersonX serves as a role model —[xEffect]→ inspires others",
    "0.351   PersonX explains his role —[xReact]→ responsible",

    # === Query: I provide financial support to the members.
    "0.456   PersonX provides financial assistance —[xNeed]→ to be able to afford it",
    "0.456   PersonX provides financial assistance —[xIntent]→ to help his friends",
    "0.443   PersonX provides support to someone in need —[xAttr]→ supportive",
    "0.443   PersonX provides support to someone in need —[xNeed]→ to feel like she had the power to help someone.",
    "0.437   PersonX believes that the funding would be appreciated —[xAttr]→ enthusiastic",
    "0.437   PersonX believes that the funding would be appreciated —[xEffect]→ receives funding",
    "0.437   PersonX believes that the funding would be appreciated —[xWant]→ to make the grant happen",
    "0.437   PersonX believes that the funding would be appreciated —[xWant]→ to see the project through",
    "0.437   PersonX believes that the funding would be appreciated —[xReact]→ optimistic",
    "0.424   PersonX supports other charities —[xAttr]→ generous"
]


converted_edges = convert_atomic_to_edges(atomic_inferences)
print("Converted Inferences:")
for e in converted_edges:
    print(e)
