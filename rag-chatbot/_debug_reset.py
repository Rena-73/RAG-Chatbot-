import shutil
import tempfile

from qdrant_client import QdrantClient, models

d = tempfile.mkdtemp()
c = QdrantClient(path=d)
c.create_collection("t", vectors_config=models.VectorParams(size=3, distance=models.Distance.COSINE))
c.upsert("t", points=[models.PointStruct(id=1, vector=[1.0, 0, 0], payload={"a": 1})], wait=True)
print("count before", c.count("t", exact=True).count)

# Delete every point using a match-all filter.
c.delete("t", points_selector=models.FilterSelector(filter=models.Filter()), wait=True)
print("count after filter-delete", c.count("t", exact=True).count)
print("scroll", c.scroll("t", limit=10))

# Now confirm delete_collection + create still resurrects, so we know the
# filter-delete is the one that works.
c.delete_collection("t")
c.create_collection("t", vectors_config=models.VectorParams(size=3, distance=models.Distance.COSINE))
print("count after recreate", c.count("t", exact=True).count)
c.close()
shutil.rmtree(d, ignore_errors=True)
