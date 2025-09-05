import sqlite3, sqlite_vec, os
DB = 'gemma_embeddings.db'
if os.path.exists(DB): os.remove(DB)
db = sqlite3.connect(DB)
db.enable_load_extension(True); sqlite_vec.load(db); db.enable_load_extension(False)
db.execute('CREATE VIRTUAL TABLE vec_items USING vec0(embedding float[768], content TEXT)')
db.commit()
print('Empty vector DB created → gemma_embeddings.db')