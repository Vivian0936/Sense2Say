import csv, gzip
from collections import Counter

def list_relations(csv_path):
    rel_counter = Counter()
    with gzip.open(csv_path, "rt", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        for row in reader:
            if len(row) < 3 or not row[0].startswith("/a/"):
                continue
            rel_counter[row[1]] += 1
    return rel_counter.most_common()

relations = list_relations("conceptnet-assertions-5.7.0.csv.gz")
for rel, count in relations:
    print(f"{rel}: {count}")


'''
(commonsense) yang-24@gpu1:~/conceptGraph/conceptnet$ python3 relation.py 
/r/ExternalURL: 9744937
/r/RelatedTo: 9130311
/r/Synonym: 6702880
/r/FormOf: 3834594
/r/DerivedFrom: 1049465
/r/HasContext: 809728
/r/IsA: 611423
/r/EtymologicallyRelatedTo: 593998
/r/SymbolOf: 388960
/r/EtymologicallyDerivedFrom: 282703
/r/AtLocation: 108891
/r/Causes: 90029
/r/UsedFor: 80136
/r/MotivatedByGoal: 72657
/r/HasSubevent: 72061
/r/Antonym: 65910
/r/DistinctFrom: 64856
/r/CapableOf: 54188
/r/SimilarTo: 43478
/r/PartOf: 43002
/r/NotDesires: 25754
/r/HasPrerequisite: 25411
/r/CausesDesire: 24899
/r/Desires: 24887
/r/HasProperty: 21718
/r/HasA: 17734
/r/MadeOf: 16525
/r/HasFirstSubevent: 15858
/r/MannerOf: 12886
/r/DefinedAs: 11187
/r/ReceivesAction: 6045
/r/ObstructedBy: 5077
/r/dbpedia/genre: 3824
/r/HasLastSubevent: 3370
/r/NotUsedFor: 3137
/r/dbpedia/genus: 2937
/r/InstanceOf: 2416
/r/dbpedia/influencedBy: 1273
/r/dbpedia/occupation: 1043
/r/dbpedia/language: 916
/r/dbpedia/field: 643
/r/dbpedia/knownFor: 607
/r/dbpedia/product: 519
/r/dbpedia/capital: 459
/r/Entails: 405
/r/CreatedBy: 391
/r/NotCapableOf: 329
/r/NotHasProperty: 327
/r/dbpedia/leader: 84
/r/LocatedNear: 49


'''