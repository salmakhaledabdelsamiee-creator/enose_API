from flask import Flask, request, jsonify, render_template,session
from flask_sqlalchemy import SQLAlchemy
import numpy as np
import pandas as pd
import joblib
import os

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

app = Flask(__name__)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///site.db' # Example for SQLite
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False # Recommended to disable
db = SQLAlchemy(app)

# Load the model and scaler
model = joblib.load('C:/Users/Salma/Documents/E-Nose/Code/AI/model.pkl')
scaler = joblib.load('C:/Users/Salma/Documents/E-Nose/Code/AI/scaler.pkl')


class result(db.Model):
    ID = db.Column(db.Integer,primary_key = True)
    result = db.Column(db.Integer)

    def __repr__(self):
        return f'<Result {self.result}>'
    def to_dict(self):
        return {
            'Result': self.result
        }

with app.app_context():
        db.create_all()

@app.route( '/', methods=['POST'])
def home():
    output = ""
    if request.method == 'POST':
        try:
            data = request.get_json()
            MQ2 = data.get('MQ2')
            MQ4 = data.get('MQ4')          
            MQ5 = data.get('MQ5')          
            MQ7 = data.get('MQ7')          
            MQ135 = data.get('MQ135') 
                  
            
            # Create an array from the input data
            features = pd.DataFrame(np.array([[MQ2, MQ4, MQ5, MQ7,MQ135]]).reshape(1,-1))
            # Scale the features
            features= pd.DataFrame(scaler.transform(features))
            features = features.values.reshape(features.shape[0],features.shape[1],1)
            # Predict
            prediction = model.predict(features)
            fruits = ['Banana','Apple']
            if prediction[0] < 0.5:
              output = 0
            elif prediction[0] > 0.5:
              output = 1
            else:
               output = 0.5
            output = result(result = output)
            db.session.add(output)
          
            # Commit the changes to the database
            db.session.commit()  
            return jsonify({
                "Status":"Success"})
            
        except:
            output = result(result = 2)
            db.session.add(output)
          
            # Commit the changes to the database
            db.session.commit()  
            return jsonify({
                "Status":"Error",
                "Error":output})
            
        
@app.route( '/result', methods=['GET'])
def get_result():
   output  = result.query.get(1)
   item_to_delete = result.query.get_or_404(1)
   db.session.delete(item_to_delete)
   db.session.commit()
   return jsonify(output.to_dict())

if __name__ == '__main__':
    app.run(debug=True)
