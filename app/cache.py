import hashlib
from typing import Optional
import time

class ResponseCache:

    def __init__(self,ttl_seconds:int = 300):
        self.ttl_seconds = ttl_seconds
        self.misses = 0
        self.hits = 0
        self._cache = {}

    def __make_key(self,query:str)->str:
        normalised = query.lower().strip()
        return hashlib.sha256(normalised.encode()).hexdigest()

    def get(self,query:str)->Optional[str]:

        key = self.__make_key(query)

        if key in self._cache:
            entry = self._cache[key]
            if time.time() - entry["timestamp"] < self.ttl_seconds:
                self.hits+=1
                return entry["response"]
            else :
                del self._cache[key]
        self.misses +=1
        return None        

    def set(self,query:str,response:str)->None:
        key = self.__make_key(query)
        self._cache[key] = {
            "response":response,
            "query":query,
            "timestamp":time.time()
        }

    @property
    def stats(self):
        total = self.hits + self.misses
        hit_rate = self.hits / total if total>0 else 0.0
        return{
            "hits":self.hits,
            "misses":self.misses,
            "hit_rate":hit_rate,
            "cached_entries":len(self._cache)
        }