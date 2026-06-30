import onnxruntime as ort
import numpy as np
from PIL import Image
import io

CLASSES = [
    'Head_Lice', 'dandruff', 'Alopecia_Areata', 'Psoriasis',
    'Folliculitis', 'Contact_Dermatitis', 'dry_hair', 'grey_hair', 'low_hair_density'
]

DIAGNOSIS_INFO = {
    'Head_Lice': {
        'he': 'כינים',
        'severity': 'high',
        'recommendations': [
            'השתמש בשמפו נגד כינים (פרמטרין או דימטיקון)',
            'סרק את השיער עם מסרק ייעודי לכינים כל יומיים',
            'כבס מצעים ובגדים במים חמים (60°C לפחות)',
            'בדוק את שאר בני המשפחה',
            'פנה לרופא ילדים לאישור הטיפול'
        ]
    },
    'dandruff': {
        'he': 'קשקשים',
        'severity': 'low',
        'recommendations': [
            'השתמש בשמפו נגד קשקשים (עם zinc pyrithione או selenium sulfide)',
            'הימנע ממים חמים מדי בשטיפת ראש',
            'שטוף ראש באופן סדיר (לא יותר מדי ולא פחות מדי)',
            'הפחת סטרס שעלול להחמיר קשקשים'
        ]
    },
    'Alopecia_Areata': {
        'he': 'נשירת שיער',
        'severity': 'medium',
        'recommendations': [
            'פנה לדרמטולוג לאבחון מדויק',
            'בדוק רמות ברזל, ויטמין D וברזל בדם',
            'הימנע ממתיחת שיער חזקה',
            'שקול טיפולים כגון מינוקסידיל (בייעוץ רופא)'
        ]
    },
    'Psoriasis': {
        'he': 'פסוריאזיס בקרקפת',
        'severity': 'medium',
        'recommendations': [
            'פנה לדרמטולוג - פסוריאזיס דורש טיפול מקצועי',
            'השתמש בשמפו עם coal tar או salicylic acid',
            'הימנע מגירוד שעלול להחמיר את המצב',
            'שמור על לחות הקרקפת'
        ]
    },
    'Folliculitis': {
        'he': 'דלקת זקיקי שיער',
        'severity': 'medium',
        'recommendations': [
            'פנה לרופא - עלול להצריך אנטיביוטיקה',
            'הימנע ממגע ידיים ישיר עם הקרקפת',
            'שמור על ניקיון הקרקפת',
            'הימנע ממוצרי שיער שמנוניים'
        ]
    },
    'Contact_Dermatitis': {
        'he': 'דלקת עור אלרגית',
        'severity': 'medium',
        'recommendations': [
            'זהה וסלק את החומר המגרה (צבע שיער, שמפו, מוצרי עיצוב)',
            'פנה לדרמטולוג לטיפול',
            'הימנע משריטת האזור',
            'ניתן להשתמש בקורטיזון קל (בייעוץ רופא)'
        ]
    },
    'dry_hair': {
        'he': 'שיער יבש',
        'severity': 'low',
        'recommendations': [
            'השתמש במרכך שיער לאחר כל שטיפה',
            'הפחת שימוש במייבש שיער ומחליק',
            'שים מסכת שיער מזינה פעם בשבוע',
            'שתה הרבה מים'
        ]
    },
    'grey_hair': {
        'he': 'שיער אפור',
        'severity': 'none',
        'recommendations': [
            'שיער אפור הוא תופעה טבעית',
            'ניתן לצבוע את השיער אם רוצים',
            'תזונה עשירה בויטמין B12 עשויה לסייע'
        ]
    },
    'low_hair_density': {
        'he': 'דלילות שיער',
        'severity': 'low',
        'recommendations': [
            'בדוק רמות ברזל, אבץ וויטמין D',
            'שקול שימוש במינוקסידיל (בייעוץ רופא)',
            'הימנע ממתיחות שיער',
            'תזונה עשירה בחלבון'
        ]
    }
}


class ScalpDetector:
    def __init__(self, model_path: str):
        self.session = ort.InferenceSession(
            model_path,
            providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
        )
        self.input_name = self.session.get_inputs()[0].name
        self.img_size = 640

    def preprocess(self, image_bytes: bytes):
        img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        orig_w, orig_h = img.size
        img_resized = img.resize((self.img_size, self.img_size))
        arr = np.array(img_resized, dtype=np.float32) / 255.0
        arr = arr.transpose(2, 0, 1)
        arr = np.expand_dims(arr, 0)
        return arr, (orig_w, orig_h)

    def postprocess(self, outputs, conf_threshold: float = 0.3):
        preds = outputs[0][0].T  # [8400, nc+4]
        boxes, scores, class_ids = [], [], []
        for pred in preds:
            class_probs = pred[4:]
            class_id = int(np.argmax(class_probs))
            confidence = float(class_probs[class_id])
            if confidence >= conf_threshold:
                boxes.append(pred[:4].tolist())
                scores.append(confidence)
                class_ids.append(class_id)
        return boxes, scores, class_ids

    def predict(self, image_bytes: bytes, conf_threshold: float = 0.3) -> dict:
        arr, orig_size = self.preprocess(image_bytes)
        outputs = self.session.run(None, {self.input_name: arr})
        boxes, scores, class_ids = self.postprocess(outputs, conf_threshold)

        detections = []
        seen_classes = set()

        # מיון לפי ביטחון - הגבוה ביותר קודם
        for box, score, class_id in sorted(zip(boxes, scores, class_ids), key=lambda x: -x[1]):
            if class_id >= len(CLASSES):
                continue
            class_name = CLASSES[class_id]
            if class_name in seen_classes:
                continue
            seen_classes.add(class_name)
            info = DIAGNOSIS_INFO.get(class_name, {})
            detections.append({
                'class': class_name,
                'class_he': info.get('he', class_name),
                'confidence': round(score * 100, 1),
                'severity': info.get('severity', 'unknown'),
                'recommendations': info.get('recommendations', [])
            })

        if not detections:
            return {
                'status': 'healthy',
                'detections': [{
                    'class': 'healthy',
                    'class_he': 'שיער תקין',
                    'confidence': 99.0,
                    'severity': 'none',
                    'recommendations': ['לא זוהו בעיות בשיער. המשך לשמור על היגיינת שיער תקינה!']
                }]
            }

        primary = detections[0]
        status = 'issue_found'
        if primary['severity'] in ('high',):
            status = 'urgent'

        return {
            'status': status,
            'detections': detections
        }


_detector: ScalpDetector | None = None


def get_detector(model_path: str = 'best.onnx') -> ScalpDetector:
    global _detector
    if _detector is None:
        _detector = ScalpDetector(model_path)
    return _detector
