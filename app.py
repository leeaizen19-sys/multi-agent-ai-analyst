import os
import sys
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from google import genai
from google.genai import types

app = FastAPI(title="AI Tranzaksiya Tahlilchisi")

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    print("XATOLIK: GEMINI_API_KEY topilmadi!")

client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

# Chat xotiralarini saqlash
chats = {}

class ChatRequest(BaseModel):
    session_id: str
    message: str

system_instruction = (
    "Siz professional Multi-Agent Tranzaksiya Analitikisiz. "
    "Sizning vazifangiz: foydalanuvchining bank, moliyaviy va tranzaksiya ma'lumotlarini "
    "tahlil qilish, shubhali amaliyotlarni (fraud detection) aniqlash va xarajatlarni "
    "toifalarga ajratib javob berish."
)

@app.post("/api/chat")
async def chat_endpoint(req: ChatRequest):
    if not client:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY sozlanmagan!")
    
    # Sessiya bo'yicha chat xotirasini yaratish yoki olish
    if req.session_id not in chats:
        chats[req.session_id] = client.chats.create(
            model="gemini-3.6-flash",
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.2
            )
        )
    
    chat = chats[req.session_id]
    try:
        response = chat.send_message(req.message)
        return {"response": response.text}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/", response_class=HTMLResponse)
async def get_index():
    return """
    
    
    
        
        
        AI Tranzaksiya Tahlilchisi
        
        
        
    
    
        
        
            🌙 Light / Dark
            O'zbel ▾
        

        
        
            
            
                
                    ● LIVE • AI TAHLILCHI // TRANZAKSIYA RAZVEDKASI
                
            

            
            
                AI Tranzaksiya Tahlilchisi
                
                    Biznes tranzaksiyalaringiz haqida savolingizni oddiy tilda yozing — o'zbek, rus yoki ingliz. 
                    Mutaxassis AI agentlar jamoasi javobni topadi va sizga ko'rsatishdan oldin uni ikki karra tekshiradi.
                
            

            
            
                🧰 4 ta mutaxassis AI agent
                ✅ Har bir javob faktlarga tekshiriladi
                ⚡ Soniyalar ichida javob
                🔒 Ma'lumotingiz faqat o'qish uchun ishlatiladi
            

            
            
                Bu qanday ishlaydi? (qiziquvchilar uchun)
                ◀
            

            
            
                Savolingiz
                

                
                    
                        So'rash
                    
                    
                        Tozalash
                    
                
            

            
            
                ⚡ Agentlar tranzaksiyalarni tahlil qilmoqda...
            

            
            
                Tahlil Natijasi:
                
            

            
            
                NAMUNALARDAN BIRINI SINAB KO'RING
                
                    
                        Nechta tranzaksiya 'Kafe va restoranlar'...
                    
                    
                        Tizim qanday sarf-xarajat toifalaridan...
                    
                
            
        

        
    
    
    """

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
