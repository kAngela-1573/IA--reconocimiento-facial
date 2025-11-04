import kivy
from kivy.app import App
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.camera import Camera
from kivy.uix.button import Button
from kivy.uix.label import Label
from kivy.uix.image import Image
from kivy.clock import Clock
from kivy.graphics.texture import Texture
import cv2
import numpy as np
import tensorflow as tf
import json
from datetime import datetime

class FaceRecognitionApp(BoxLayout):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.orientation = 'vertical'
        self.padding = 10
        
        # Título
        self.title_label = Label(
            text='RECONOCIMIENTO FACIAL',
            size_hint=(1, 0.1),
            font_size='20sp',
            bold=True
        )
        self.add_widget(self.title_label)
        
        # Cámara
        self.camera = Camera(
            resolution=(640, 480), 
            play=True,
            size_hint=(1, 0.6)
        )
        self.add_widget(self.camera)
        
        # Botones
        button_layout = BoxLayout(size_hint=(1, 0.1))
        
        self.capture_btn = Button(
            text='📷 CAPTURAR Y ANALIZAR',
            background_color=(0.2, 0.6, 1, 1)
        )
        self.capture_btn.bind(on_press=self.capture_and_analyze)
        button_layout.add_widget(self.capture_btn)
        
        self.switch_btn = Button(
            text='🔄 CAMBIAR CÁMARA',
            background_color=(0.3, 0.8, 0.3, 1)
        )
        self.switch_btn.bind(on_press=self.switch_camera)
        button_layout.add_widget(self.switch_btn)
        
        self.add_widget(button_layout)
        
        # Resultado
        self.result_label = Label(
            text='Presiona CAPTURAR para reconocimiento',
            size_hint=(1, 0.2),
            font_size='16sp'
        )
        self.add_widget(self.result_label)
        
        # Cargar modelo y configuración
        self.load_model()

    def load_model(self):
        """Cargar modelo TensorFlow Lite y configuración"""
        try:
            # Cargar configuración
            with open('model_config.json', 'r') as f:
                self.config = json.load(f)
            
            # Cargar modelo TFLite
            self.interpreter = tf.lite.Interpreter(model_path='face_model.tflite')
            self.interpreter.allocate_tensors()
            
            self.input_details = self.interpreter.get_input_details()
            self.output_details = self.interpreter.get_output_details()
            
            self.result_label.text = '✅ Modelo cargado correctamente!'
            
        except Exception as e:
            self.result_label.text = f'❌ Error cargando modelo: {str(e)}'

    def switch_camera(self, instance):
        """Cambiar entre cámaras frontal/trasera"""
        self.camera.index = (self.camera.index + 1) % 2

    def capture_and_analyze(self, instance):
        """Capturar imagen y analizar"""
        try:
            # Obtener textura de la cámara
            texture = self.camera.texture
            if texture:
                # Convertir a imagen OpenCV
                size = texture.size
                pixels = texture.pixels
                
                # Crear imagen PIL y convertir a OpenCV
                from PIL import Image
                pil_image = Image.frombytes(mode='RGBA', size=size, data=pixels)
                rgb_image = pil_image.convert('RGB')
                image_array = np.array(rgb_image)
                
                # Procesar y reconocer
                result = self.process_image(image_array)
                
                # Mostrar resultado
                if result['confidence'] > 60:
                    self.result_label.text = (
                        f"✅ PERSONA: {result['person']}\n"
                        f"📊 CONFIANZA: {result['confidence']:.1f}%\n"
                        f"🎯 ESTADO: {result['status']}"
                    )
                else:
                    self.result_label.text = (
                        f"⚠️  PERSONA: {result['person']}\n"
                        f"📊 CONFIANZA: {result['confidence']:.1f}%\n"
                        f"💡 Consejo: Acércate más a la cámara"
                    )
                    
        except Exception as e:
            self.result_label.text = f'❌ Error: {str(e)}'

    def process_image(self, image):
        """Procesar imagen para reconocimiento"""
        try:
            # Preprocesamiento (igual que en Colab)
            img = cv2.resize(image, (224, 224))
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            
            # Preprocesar para EfficientNet
            img = tf.keras.applications.efficientnet.preprocess_input(img)
            img = np.expand_dims(img, axis=0).astype(np.float32)
            
            # Inferencia
            self.interpreter.set_tensor(self.input_details[0]['index'], img)
            self.interpreter.invoke()
            
            predictions = self.interpreter.get_tensor(self.output_details[0]['index'])
            predicted_class = np.argmax(predictions[0])
            confidence = predictions[0][predicted_class] * 100
            
            # Obtener nombre de persona
            person_name = self.config['class_names'][predicted_class]
            
            # Determinar estado
            if confidence >= 80:
                status = "ALTA CONFIANZA"
            elif confidence >= 60:
                status = "CONFIANZA MEDIA"
            else:
                status = "BAJA CONFIANZA"
            
            return {
                'person': person_name,
                'confidence': confidence,
                'status': status
            }
            
        except Exception as e:
            return {
                'person': 'Error',
                'confidence': 0,
                'status': f'Error: {str(e)}'
            }

class FaceRecognitionApp(App):
    def build(self):
        self.title = 'Reconocimiento Facial App'
        return FaceRecognitionApp()

if __name__ == '__main__':
    FaceRecognitionApp().run()