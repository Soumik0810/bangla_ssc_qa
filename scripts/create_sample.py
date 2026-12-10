"""Create illustrative math QA. Not a research benchmark."""
import json
from pathlib import Path
rows=[]
for i in range(1, 31):
    x=i%7+1; b=i+2; y=2*x+b
    if i%3==0:
        q=f'If 2x + {b} = {y}, find x.'
        a=f'Subtract {b} from both sides: 2x = {y-b}. Divide by 2: x = {x}.'
    elif i%3==1:
        q=f'যদি 2x + {b} = {y} হয়, x এর মান নির্ণয় কর।'
        a=f'উভয় পাশ থেকে {b} বিয়োগ করলে, 2x = {y-b}। উভয় পাশকে 2 দিয়ে ভাগ করলে x = {x}।'
    else:
        q=f'Solve কর: 2x + {b} = {y}. x কত?'
        a=f'প্রথমে {b} subtract করি: 2x = {y-b}. Then divide by 2, তাই x = {x}।'
    rows.append({'id':f'sample_{i:02}', 'Question_OCR':q,'Answer_OCR':a,'source_id':f'illustration_{(i-1)//2:02}',
      'Question_Image':f'illustration_{(i-1)//2:02}_Q{i:02}.png','Answer_Image':'','final_answer':str(x)})
p=Path(__file__).resolve().parents[1]/'data'/'sample.json'
p.write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
