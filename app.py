from flask import Flask, render_template, request, jsonify, redirect, url_for, flash
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from flask_cors import CORS
import pickle
import json
import numpy as np
import os
import re
import csv
import secrets
from urllib.parse import quote_plus
from dotenv import load_dotenv
from datetime import datetime, timedelta
from collections import Counter
from functools import wraps

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
load_dotenv(os.path.join(BASE_DIR, '.env'))

app = Flask(__name__)
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY') or secrets.token_hex(32)
DB_USER = os.environ.get('DB_USER', 'root')
DB_PASSWORD = quote_plus(os.environ.get('DB_PASSWORD', ''))
DB_HOST = os.environ.get('DB_HOST', 'localhost')
DB_PORT = os.environ.get('DB_PORT', '3306')
DB_NAME = os.environ.get('DB_NAME', 'crop_information')
app.config['SQLALCHEMY_DATABASE_URI'] = (
    f"mysql+pymysql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}?charset=utf8mb4"
)
app.config['SQLALCHEMY_ENGINE_OPTIONS'] = {'pool_pre_ping': True, 'pool_recycle': 280}
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['SESSION_COOKIE_HTTPONLY'] = True
app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'
app.config['REMEMBER_COOKIE_HTTPONLY'] = True
app.config['REMEMBER_COOKIE_DURATION'] = timedelta(days=7)

db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'
CORS(app)

print("=" * 50)
print("Starting Smart Crop Prediction System...")
print("=" * 50)

# -------------------- Database Models --------------------
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(200), nullable=False)
    is_admin = db.Column(db.Boolean, default=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    predictions = db.relationship('Prediction', backref='user', lazy=True)

class Prediction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    N = db.Column(db.Float)
    P = db.Column(db.Float)
    K = db.Column(db.Float)
    temperature = db.Column(db.Float)
    humidity = db.Column(db.Float)
    ph = db.Column(db.Float)
    rainfall = db.Column(db.Float)
    predicted_crop = db.Column(db.String(50))
    confidence = db.Column(db.Float)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

class SavedCropPlan(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    crop_name = db.Column(db.String(80), nullable=False)
    N = db.Column(db.Float)
    P = db.Column(db.Float)
    K = db.Column(db.Float)
    temperature = db.Column(db.Float)
    humidity = db.Column(db.Float)
    ph = db.Column(db.Float)
    rainfall = db.Column(db.Float)
    confidence = db.Column(db.Float)
    fertilizer_advice = db.Column(db.Text)
    irrigation_advice = db.Column(db.Text)
    crop_calendar = db.Column(db.Text)
    disease_tips = db.Column(db.Text)
    note = db.Column(db.String(255), default='Saved from Smart Crop Prediction result')
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    user = db.relationship('User', backref=db.backref('saved_plans', lazy=True, cascade='all, delete-orphan'))

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# -------------------- Admin decorator --------------------
def admin_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not current_user.is_authenticated or not current_user.is_admin:
            flash('You need admin privileges to access this page.', 'danger')
            return redirect(url_for('home'))
        return f(*args, **kwargs)
    return decorated_function

# -------------------- Decision Tree Class --------------------
class DecisionTreeFromScratch:
    def __init__(self, max_depth=None, min_samples_split=2, n_features=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.n_features = n_features
        self.tree = None
        
    def fit(self, X, y):
        self.n_features = X.shape[1] if not self.n_features else min(self.n_features, X.shape[1])
        self.tree = self._grow_tree(X, y)
        
    def _grow_tree(self, X, y, depth=0):
        n_samples, n_feats = X.shape
        n_labels = len(np.unique(y))
        
        if (self.max_depth is not None and depth >= self.max_depth) or n_labels == 1 or n_samples < self.min_samples_split:
            leaf_value = self._most_common_label(y)
            return {'type': 'leaf', 'value': leaf_value, 'samples': n_samples}
        
        feat_idxs = np.random.choice(n_feats, self.n_features, replace=False)
        best_feat, best_thresh = self._best_split(X, y, feat_idxs)
        
        if best_feat is None:
            return {'type': 'leaf', 'value': self._most_common_label(y), 'samples': n_samples}
        
        left_idxs = np.argwhere(X[:, best_feat] <= best_thresh).flatten()
        right_idxs = np.argwhere(X[:, best_feat] > best_thresh).flatten()
        
        left_subtree = self._grow_tree(X[left_idxs], y[left_idxs], depth + 1)
        right_subtree = self._grow_tree(X[right_idxs], y[right_idxs], depth + 1)
        
        return {
            'type': 'node',
            'feature': best_feat,
            'threshold': best_thresh,
            'left': left_subtree,
            'right': right_subtree,
            'samples': n_samples
        }
    
    def _best_split(self, X, y, feat_idxs):
        best_gain = -1
        split_idx, split_thresh = None, None
        
        for feat_idx in feat_idxs:
            X_column = X[:, feat_idx]
            thresholds = np.unique(X_column)
            for threshold in thresholds:
                gain = self._information_gain(y, X_column, threshold)
                if gain > best_gain:
                    best_gain = gain
                    split_idx = feat_idx
                    split_thresh = threshold
        return split_idx, split_thresh
    
    def _information_gain(self, y, X_column, threshold):
        parent_entropy = self._entropy(y)
        left_idxs = np.argwhere(X_column <= threshold).flatten()
        right_idxs = np.argwhere(X_column > threshold).flatten()
        if len(left_idxs) == 0 or len(right_idxs) == 0:
            return 0
        n = len(y)
        n_left, n_right = len(left_idxs), len(right_idxs)
        e_left, e_right = self._entropy(y[left_idxs]), self._entropy(y[right_idxs])
        child_entropy = (n_left / n) * e_left + (n_right / n) * e_right
        return parent_entropy - child_entropy
    
    def _entropy(self, y):
        hist = np.bincount(y)
        ps = hist / len(y)
        return -np.sum([p * np.log2(p) for p in ps if p > 0])
    
    def _most_common_label(self, y):
        counter = Counter(y)
        return counter.most_common(1)[0][0]
    
    def predict(self, X):
        return np.array([self._traverse_tree(x, self.tree) for x in X])
    
    def _traverse_tree(self, x, node):
        if node['type'] == 'leaf':
            return node['value']
        if x[node['feature']] <= node['threshold']:
            return self._traverse_tree(x, node['left'])
        return self._traverse_tree(x, node['right'])

# -------------------- Random Forest Class --------------------
class RandomForestFromScratch:
    def __init__(self, n_trees=10, max_depth=10, min_samples_split=2, n_features=None):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.n_features = n_features
        self.trees = []
        
    def fit(self, X, y):
        self.trees = []
        n_samples = X.shape[0]
        for i in range(self.n_trees):
            idxs = np.random.choice(n_samples, n_samples, replace=True)
            X_bootstrap = X[idxs]
            y_bootstrap = y[idxs]
            tree = DecisionTreeFromScratch(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                n_features=self.n_features
            )
            tree.fit(X_bootstrap, y_bootstrap)
            self.trees.append(tree)
    
    def predict(self, X):
        tree_predictions = np.array([tree.predict(X) for tree in self.trees])
        predictions = []
        for i in range(X.shape[0]):
            votes = tree_predictions[:, i]
            predictions.append(Counter(votes).most_common(1)[0][0])
        return np.array(predictions)
    
    def predict_proba(self, X):
        tree_predictions = np.array([tree.predict(X) for tree in self.trees])
        n_classes = 22  # As per your notebook
        probas = []
        for i in range(X.shape[0]):
            votes = tree_predictions[:, i]
            vote_counts = Counter(votes)
            proba = [vote_counts.get(c, 0) / self.n_trees for c in range(n_classes)]
            probas.append(proba)
        return np.array(probas)

# -------------------- Load Model --------------------
model_path = os.path.join(BASE_DIR, 'model', 'random_forest_model.pkl')
scaler_path = os.path.join(BASE_DIR, 'model', 'scaler_params.json')
mappings_path = os.path.join(BASE_DIR, 'model', 'label_mappings.json')

print("Loading model files...")

try:
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    print("✓ Model loaded successfully")
except Exception as e:
    print(f"✗ Error loading model: {e}")
    model = None

try:
    with open(scaler_path, 'r') as f:
        scaler_params = json.load(f)
        mean_values = np.array(scaler_params['mean'])
        std_values = np.array(scaler_params['std'])
        feature_names = scaler_params['feature_names']
    print("✓ Scaler parameters loaded successfully")
except Exception as e:
    print(f"✗ Error loading scaler parameters: {e}")
    mean_values = None
    std_values = None

try:
    with open(mappings_path, 'r') as f:
        mappings = json.load(f)
        label_mapping = mappings['label_mapping']
        reverse_mapping = mappings['reverse_mapping']
        reverse_mapping = {int(k): v for k, v in reverse_mapping.items()}
    print(f"✓ Label mappings loaded successfully - {len(reverse_mapping)} classes")
    print(f"Reverse mapping keys: {list(reverse_mapping.keys())}")
except Exception as e:
    print(f"✗ Error loading label mappings: {e}")
    reverse_mapping = {}

print("=" * 50)

# -------------------- Crop Info --------------------
crop_info = {
    'rice': {'name': 'Rice', 'icon': '🌾', 'color': '#4CAF50',
             'description': 'Rice is a staple food crop that requires high humidity and rainfall.'},
    'maize': {'name': 'Maize', 'icon': '🌽', 'color': '#FFC107',
              'description': 'Maize (corn) is a versatile crop grown in various climatic conditions.'},
    'chickpea': {'name': 'Chickpea', 'icon': '🫘', 'color': '#8B4513',
                 'description': 'Chickpea is a nutritious pulse crop that grows well in semi-arid regions.'},
    'kidneybeans': {'name': 'Kidney Beans', 'icon': '🫘', 'color': '#795548',
                    'description': 'Kidney beans are protein-rich legumes that require well-drained soil.'},
    'pigeonpeas': {'name': 'Pigeon Peas', 'icon': '🫘', 'color': '#9C27B0',
                   'description': 'Pigeon peas are drought-tolerant pulses ideal for dryland farming.'},
    'mothbeans': {'name': 'Moth Beans', 'icon': '🫘', 'color': '#FF9800',
                  'description': 'Moth beans are hardy legumes that thrive in arid conditions.'},
    'mungbean': {'name': 'Mung Bean', 'icon': '🫘', 'color': '#4CAF50',
                 'description': 'Mung beans are fast-growing legumes rich in protein.'},
    'blackgram': {'name': 'Black Gram', 'icon': '🫘', 'color': '#333333',
                  'description': 'Black gram (urad) is a pulse crop rich in phosphorus.'},
    'lentil': {'name': 'Lentil', 'icon': '🫘', 'color': '#CD853F',
               'description': 'Lentils are nutritious pulses that improve soil fertility.'},
    'pomegranate': {'name': 'Pomegranate', 'icon': '🍎', 'color': '#DC143C',
                    'description': 'Pomegranate is a fruit crop that tolerates various soil types.'},
    'banana': {'name': 'Banana', 'icon': '🍌', 'color': '#FFE135',
               'description': 'Banana requires tropical conditions with high humidity.'},
    'mango': {'name': 'Mango', 'icon': '🥭', 'color': '#FFA500',
              'description': 'Mango is a tropical fruit that requires warm temperatures.'},
    'grapes': {'name': 'Grapes', 'icon': '🍇', 'color': '#800080',
               'description': 'Grapes grow well in temperate climates with moderate rainfall.'},
    'watermelon': {'name': 'Watermelon', 'icon': '🍉', 'color': '#2E8B57',
                   'description': 'Watermelon requires warm temperatures and sandy loam soil.'},
    'muskmelon': {'name': 'Muskmelon', 'icon': '🍈', 'color': '#FFA07A',
                  'description': 'Muskmelon (cantaloupe) thrives in warm, dry conditions.'},
    'apple': {'name': 'Apple', 'icon': '🍎', 'color': '#FF0000',
              'description': 'Apple requires cold winters and moderate summers.'},
    'orange': {'name': 'Orange', 'icon': '🍊', 'color': '#FFA500',
               'description': 'Oranges grow well in subtropical regions with mild winters.'},
    'papaya': {'name': 'Papaya', 'icon': '🍈', 'color': '#FF6B6B',
               'description': 'Papaya requires tropical conditions with good drainage.'},
    'coconut': {'name': 'Coconut', 'icon': '🥥', 'color': '#8B4513',
                'description': 'Coconut thrives in coastal areas with high humidity.'},
    'cotton': {'name': 'Cotton', 'icon': '🧵', 'color': '#FFFFFF',
               'description': 'Cotton requires warm temperatures and moderate rainfall.'},
    'jute': {'name': 'Jute', 'icon': '🌿', 'color': '#DAA520',
             'description': 'Jute requires high temperature and high humidity.'},
    'coffee': {'name': 'Coffee', 'icon': '☕', 'color': '#6B4423',
               'description': 'Coffee grows best in tropical highlands with shade.'}
}

# Extra display data used by the crop detail panel. These details make the crop
# section more useful for final-year project demonstration and farmer guidance.
crop_details = {
    'rice': {
        'category': 'Cereal', 'season': 'Monsoon / Kharif', 'soil': 'Clayey or loamy soil with good water holding capacity',
        'water': 'High water requirement; standing water during early growth is helpful', 'nutrient_need': 'High nitrogen, moderate phosphorus and potassium',
        'growth_duration': '110-150 days', 'best_for': 'Lowland fields with high rainfall and humidity',
        'care_tips': ['Maintain proper bunds to retain water', 'Transplant healthy seedlings at correct spacing', 'Monitor stem borer and blast disease'],
        'harvest': 'Harvest when grains turn golden and moisture reduces', 'common_issues': ['Blast disease', 'Brown spot', 'Stem borer'],
        'farmer_note': 'Rice performs best when rainfall and humidity are high, making it suitable for wet agricultural zones.'
    },
    'maize': {
        'category': 'Cereal', 'season': 'Spring or Kharif', 'soil': 'Well-drained loam to sandy loam soil',
        'water': 'Moderate water requirement; avoid waterlogging', 'nutrient_need': 'High nitrogen demand during vegetative growth',
        'growth_duration': '90-120 days', 'best_for': 'Warm areas with balanced rainfall',
        'care_tips': ['Apply nitrogen in split doses', 'Keep field weed-free during first 45 days', 'Provide drainage during heavy rain'],
        'harvest': 'Harvest when husk becomes dry and kernels harden', 'common_issues': ['Fall armyworm', 'Stem borer', 'Leaf blight'],
        'farmer_note': 'Maize is a flexible crop and can be used for grain, fodder, and commercial food products.'
    },
    'chickpea': {
        'category': 'Pulse', 'season': 'Winter / Rabi', 'soil': 'Well-drained sandy loam or clay loam',
        'water': 'Low to moderate water; sensitive to waterlogging', 'nutrient_need': 'Low nitrogen due to nitrogen fixation; needs phosphorus',
        'growth_duration': '95-120 days', 'best_for': 'Cool and dry regions after monsoon',
        'care_tips': ['Use rhizobium-treated seed', 'Avoid excess irrigation', 'Control pod borer at flowering stage'],
        'harvest': 'Harvest when leaves dry and pods turn brown', 'common_issues': ['Pod borer', 'Wilt', 'Root rot'],
        'farmer_note': 'Chickpea improves soil fertility and is a good rotation crop after cereals.'
    },
    'kidneybeans': {
        'category': 'Pulse', 'season': 'Spring / Summer in hills', 'soil': 'Loose, fertile, well-drained loam',
        'water': 'Moderate water; consistent moisture during flowering', 'nutrient_need': 'Moderate phosphorus and potassium',
        'growth_duration': '90-110 days', 'best_for': 'Cool to moderately warm areas with good drainage',
        'care_tips': ['Avoid water stagnation around roots', 'Provide support for climbing varieties', 'Use healthy disease-free seeds'],
        'harvest': 'Harvest when pods mature and dry', 'common_issues': ['Anthracnose', 'Rust', 'Aphids'],
        'farmer_note': 'Kidney beans are protein-rich and have good market value in local and export markets.'
    },
    'pigeonpeas': {
        'category': 'Pulse', 'season': 'Kharif', 'soil': 'Well-drained loam to black soil',
        'water': 'Low to moderate water; drought tolerant once established', 'nutrient_need': 'Low nitrogen, moderate phosphorus',
        'growth_duration': '150-180 days', 'best_for': 'Dryland farming and mixed cropping systems',
        'care_tips': ['Use wider spacing for branching', 'Intercrop with cereals where suitable', 'Monitor pod fly and wilt'],
        'harvest': 'Harvest when pods turn brown and seeds become hard', 'common_issues': ['Wilt', 'Pod fly', 'Sterility mosaic'],
        'farmer_note': 'Pigeon pea is suitable for dry areas and helps improve soil structure through deep roots.'
    },
    'mothbeans': {
        'category': 'Pulse', 'season': 'Hot dry season / Kharif', 'soil': 'Sandy and light-textured soil',
        'water': 'Very low water requirement; highly drought tolerant', 'nutrient_need': 'Low nutrient demand',
        'growth_duration': '70-90 days', 'best_for': 'Arid and semi-arid regions',
        'care_tips': ['Use as a cover crop in dry fields', 'Avoid heavy irrigation', 'Control weeds early'],
        'harvest': 'Harvest when pods are dry and plants turn brown', 'common_issues': ['Yellow mosaic', 'Leaf spot', 'Aphids'],
        'farmer_note': 'Moth bean is ideal for poor soils and low rainfall areas where many crops fail.'
    },
    'mungbean': {
        'category': 'Pulse', 'season': 'Spring / Summer / Kharif', 'soil': 'Well-drained loamy soil',
        'water': 'Low to moderate water', 'nutrient_need': 'Low nitrogen, moderate phosphorus',
        'growth_duration': '60-75 days', 'best_for': 'Short-duration crop between main seasons',
        'care_tips': ['Use disease-free seed', 'Avoid waterlogging', 'Harvest pods in multiple pickings if needed'],
        'harvest': 'Harvest when most pods turn black or brown', 'common_issues': ['Yellow mosaic virus', 'Powdery mildew', 'Pod borer'],
        'farmer_note': 'Mung bean is a quick crop that supports crop rotation and soil nitrogen improvement.'
    },
    'blackgram': {
        'category': 'Pulse', 'season': 'Kharif / Summer', 'soil': 'Loam to clay loam with good drainage',
        'water': 'Low to moderate water', 'nutrient_need': 'Needs phosphorus; fixes atmospheric nitrogen',
        'growth_duration': '80-100 days', 'best_for': 'Warm areas with moderate rainfall',
        'care_tips': ['Avoid dense sowing', 'Ensure drainage during rain', 'Control yellow mosaic early'],
        'harvest': 'Harvest when pods mature and turn dark', 'common_issues': ['Yellow mosaic virus', 'Leaf curl', 'Pod borer'],
        'farmer_note': 'Black gram has good food value and is widely used for dal and fermented foods.'
    },
    'lentil': {
        'category': 'Pulse', 'season': 'Winter / Rabi', 'soil': 'Light loam to clay loam with neutral pH',
        'water': 'Low water requirement', 'nutrient_need': 'Moderate phosphorus and sulphur',
        'growth_duration': '100-120 days', 'best_for': 'Cool, dry winter climate',
        'care_tips': ['Use proper seed rate for good stand', 'Avoid excess nitrogen', 'Control weeds early'],
        'harvest': 'Harvest when plants turn yellow and pods mature', 'common_issues': ['Wilt', 'Rust', 'Aphids'],
        'farmer_note': 'Lentil is a low-input pulse crop suitable for winter cropping systems.'
    },
    'pomegranate': {
        'category': 'Fruit', 'season': 'Year-round orchard crop', 'soil': 'Well-drained sandy loam or medium black soil',
        'water': 'Moderate irrigation; drought tolerant after establishment', 'nutrient_need': 'Balanced NPK with organic manure',
        'growth_duration': 'Fruit harvest usually 5-7 months after flowering', 'best_for': 'Semi-arid areas with dry climate',
        'care_tips': ['Prune regularly for good canopy', 'Avoid waterlogging', 'Manage fruit borer and bacterial blight'],
        'harvest': 'Harvest mature fruits with attractive skin color', 'common_issues': ['Fruit borer', 'Bacterial blight', 'Fruit cracking'],
        'farmer_note': 'Pomegranate has high market value and performs well in dry regions with planned irrigation.'
    },
    'banana': {
        'category': 'Fruit', 'season': 'Year-round tropical crop', 'soil': 'Deep fertile loam with high organic matter',
        'water': 'High and regular water requirement', 'nutrient_need': 'High potassium and nitrogen requirement',
        'growth_duration': '11-14 months', 'best_for': 'Warm humid areas with irrigation facility',
        'care_tips': ['Remove unwanted suckers', 'Provide propping during bunch development', 'Apply mulch to conserve moisture'],
        'harvest': 'Harvest when fingers become plump and angularity reduces', 'common_issues': ['Panama wilt', 'Sigatoka leaf spot', 'Nematodes'],
        'farmer_note': 'Banana is profitable where water, warmth, and nutrient management are reliable.'
    },
    'mango': {
        'category': 'Fruit', 'season': 'Perennial orchard crop', 'soil': 'Deep well-drained loam or alluvial soil',
        'water': 'Low to moderate water after establishment', 'nutrient_need': 'Balanced nutrition with organic manure',
        'growth_duration': 'Fruit matures around 3-5 months after flowering', 'best_for': 'Warm tropical to subtropical regions',
        'care_tips': ['Prune diseased branches', 'Avoid irrigation during flowering', 'Control fruit fly and powdery mildew'],
        'harvest': 'Harvest mature fruits before full ripening for transport', 'common_issues': ['Fruit fly', 'Powdery mildew', 'Anthracnose'],
        'farmer_note': 'Mango is a long-term orchard crop with high commercial value when variety selection is strong.'
    },
    'grapes': {
        'category': 'Fruit', 'season': 'Perennial vine crop', 'soil': 'Well-drained sandy loam with good aeration',
        'water': 'Moderate water; avoid excess humidity near harvest', 'nutrient_need': 'Balanced NPK with micronutrients',
        'growth_duration': 'Harvest about 120-150 days after pruning', 'best_for': 'Dry climate with good sunlight',
        'care_tips': ['Train vines on trellis', 'Prune scientifically', 'Control fungal diseases with canopy aeration'],
        'harvest': 'Harvest bunches when berries reach proper sweetness', 'common_issues': ['Downy mildew', 'Powdery mildew', 'Mealy bug'],
        'farmer_note': 'Grapes need skilled pruning and disease management but can produce high returns.'
    },
    'watermelon': {
        'category': 'Fruit / Cucurbit', 'season': 'Summer', 'soil': 'Sandy loam with good drainage',
        'water': 'Moderate water; critical during flowering and fruiting', 'nutrient_need': 'Balanced NPK, good potassium for fruit quality',
        'growth_duration': '75-100 days', 'best_for': 'Warm areas with open sunny fields',
        'care_tips': ['Use raised beds in wet areas', 'Avoid overhead irrigation at flowering', 'Protect fruits from soil contact'],
        'harvest': 'Harvest when tendril near fruit dries and sound becomes dull', 'common_issues': ['Fruit fly', 'Powdery mildew', 'Wilt'],
        'farmer_note': 'Watermelon is a fast cash crop for warm seasons with good market timing.'
    },
    'muskmelon': {
        'category': 'Fruit / Cucurbit', 'season': 'Summer', 'soil': 'Sandy loam rich in organic matter',
        'water': 'Moderate water; reduce irrigation near ripening', 'nutrient_need': 'Good potassium improves sweetness',
        'growth_duration': '70-90 days', 'best_for': 'Warm dry climate with sunlight',
        'care_tips': ['Use mulch to reduce weeds', 'Maintain pollinator-friendly environment', 'Avoid waterlogging'],
        'harvest': 'Harvest when fruit aroma develops and rind color changes', 'common_issues': ['Powdery mildew', 'Fruit fly', 'Downy mildew'],
        'farmer_note': 'Muskmelon quality depends strongly on sunlight, drainage, and potassium management.'
    },
    'apple': {
        'category': 'Fruit', 'season': 'Temperate orchard crop', 'soil': 'Deep well-drained loam with organic matter',
        'water': 'Moderate irrigation; avoid water stress during fruiting', 'nutrient_need': 'Balanced nutrients with calcium for fruit quality',
        'growth_duration': 'Perennial; fruits mature in late summer to autumn', 'best_for': 'Cool high-hill climate with chilling hours',
        'care_tips': ['Train and prune trees annually', 'Thin fruits for better size', 'Manage scab and codling moth'],
        'harvest': 'Harvest when fruit color and firmness reach market stage', 'common_issues': ['Apple scab', 'Codling moth', 'Powdery mildew'],
        'farmer_note': 'Apple requires cool climate and is best suited to hill and mountain farming regions.'
    },
    'orange': {
        'category': 'Fruit', 'season': 'Subtropical orchard crop', 'soil': 'Well-drained loam with slightly acidic to neutral pH',
        'water': 'Moderate regular irrigation', 'nutrient_need': 'Nitrogen, potassium, zinc and boron are important',
        'growth_duration': 'Perennial; harvest depends on variety and climate', 'best_for': 'Subtropical areas with mild winters',
        'care_tips': ['Keep basin weed-free', 'Apply organic mulch', 'Monitor citrus psylla and fruit drop'],
        'harvest': 'Harvest fully colored mature fruits', 'common_issues': ['Citrus greening', 'Canker', 'Fruit fly'],
        'farmer_note': 'Orange orchards need balanced nutrition and pest monitoring for consistent fruit quality.'
    },
    'papaya': {
        'category': 'Fruit', 'season': 'Year-round tropical crop', 'soil': 'Well-drained sandy loam with organic matter',
        'water': 'Moderate regular water; sensitive to waterlogging', 'nutrient_need': 'High nitrogen and potassium requirement',
        'growth_duration': '8-10 months to first harvest', 'best_for': 'Warm frost-free areas',
        'care_tips': ['Plant on raised beds in rainy regions', 'Remove virus-infected plants early', 'Provide wind protection'],
        'harvest': 'Harvest when fruit shows yellow streaks', 'common_issues': ['Papaya ring spot virus', 'Root rot', 'Mealy bug'],
        'farmer_note': 'Papaya gives quick returns but needs drainage and virus management.'
    },
    'coconut': {
        'category': 'Plantation Crop', 'season': 'Perennial coastal crop', 'soil': 'Sandy loam, laterite, or alluvial soil with drainage',
        'water': 'High water requirement; performs well in humid coastal zones', 'nutrient_need': 'Potassium, chloride, and organic manure are important',
        'growth_duration': 'Perennial; bearing starts after several years', 'best_for': 'Coastal and humid tropical regions',
        'care_tips': ['Keep basins mulched', 'Irrigate during dry spells', 'Monitor rhinoceros beetle and red palm weevil'],
        'harvest': 'Harvest mature nuts at regular intervals', 'common_issues': ['Rhinoceros beetle', 'Red palm weevil', 'Bud rot'],
        'farmer_note': 'Coconut is a long-term crop with multiple uses including oil, food, fiber, and coir.'
    },
    'cotton': {
        'category': 'Fiber Crop', 'season': 'Kharif', 'soil': 'Deep black cotton soil or well-drained loam',
        'water': 'Moderate water; avoid waterlogging', 'nutrient_need': 'High potassium and balanced nitrogen',
        'growth_duration': '150-180 days', 'best_for': 'Warm regions with long frost-free period',
        'care_tips': ['Use recommended spacing', 'Control sucking pests early', 'Avoid excess nitrogen that increases pest attack'],
        'harvest': 'Pick opened bolls in multiple rounds', 'common_issues': ['Bollworm', 'Whitefly', 'Leaf curl'],
        'farmer_note': 'Cotton is a major cash crop and requires careful pest management.'
    },
    'jute': {
        'category': 'Fiber Crop', 'season': 'Kharif / Monsoon', 'soil': 'Alluvial loam with good moisture',
        'water': 'High moisture and rainfall requirement', 'nutrient_need': 'Moderate nitrogen and potassium',
        'growth_duration': '100-120 days', 'best_for': 'Warm humid regions with standing moisture',
        'care_tips': ['Thin plants for uniform growth', 'Keep field weed-free early', 'Ret properly after harvest for fiber quality'],
        'harvest': 'Harvest at flowering stage for quality fiber', 'common_issues': ['Stem rot', 'Root rot', 'Semilooper'],
        'farmer_note': 'Jute is suited to humid monsoon areas and is important for natural fiber production.'
    },
    'coffee': {
        'category': 'Plantation Crop', 'season': 'Perennial shade crop', 'soil': 'Deep fertile well-drained soil rich in organic matter',
        'water': 'Moderate rainfall with dry period for flowering', 'nutrient_need': 'Balanced NPK and organic manure',
        'growth_duration': 'Perennial; berries mature several months after flowering', 'best_for': 'Tropical highlands with shade and humidity',
        'care_tips': ['Maintain shade trees', 'Prune for ventilation', 'Control coffee berry borer and leaf rust'],
        'harvest': 'Pick ripe red cherries selectively', 'common_issues': ['Leaf rust', 'Berry borer', 'Root disease'],
        'farmer_note': 'Coffee performs best in shaded highland areas and needs quality-focused harvesting.'
    }
}

for crop_key, details in crop_details.items():
    if crop_key in crop_info:
        crop_info[crop_key].update(details)

feature_units = {
    'N': 'ppm', 'P': 'ppm', 'K': 'ppm', 'temperature': '°C',
    'humidity': '%', 'ph': 'pH', 'rainfall': 'mm'
}

def enrich_crop_info_with_dataset_stats():
    dataset_path = os.path.join(BASE_DIR, 'Crop_recommendation.csv')
    if not os.path.exists(dataset_path):
        return
    grouped = {}
    try:
        with open(dataset_path, newline='', encoding='utf-8') as csvfile:
            reader = csv.DictReader(csvfile)
            for row in reader:
                label = row.get('label')
                if label not in crop_info:
                    continue
                grouped.setdefault(label, []).append(row)
        for crop_key, rows in grouped.items():
            profile = {}
            for feature in ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']:
                vals = [float(r[feature]) for r in rows if r.get(feature) not in (None, '')]
                if vals:
                    profile[feature] = {
                        'min': round(min(vals), 2),
                        'max': round(max(vals), 2),
                        'avg': round(sum(vals) / len(vals), 2),
                        'unit': feature_units[feature]
                    }
            crop_info[crop_key]['dataset_profile'] = profile
            crop_info[crop_key]['sample_count'] = len(rows)
    except Exception as exc:
        print(f"Could not enrich crop info from dataset: {exc}")

enrich_crop_info_with_dataset_stats()


# -------------------- Helper Functions --------------------
def engineer_features(N, P, K, temperature, humidity, ph, rainfall):
    NPK_ratio = (N + P + K) / 3
    N_K_ratio = N / (K + 1)
    P_K_ratio = P / (K + 1)
    temp_humidity_product = temperature * humidity
    rainfall_temp_ratio = rainfall / (temperature + 1)
    return np.array([N, P, K, temperature, humidity, ph, rainfall,
                     NPK_ratio, N_K_ratio, P_K_ratio,
                     temp_humidity_product, rainfall_temp_ratio])


PASSWORD_MIN_LENGTH = 8

def validate_password_strength(password, username='', email=''):
    """Return (True, '') when strong; otherwise (False, reason)."""
    username = (username or '').lower()
    email_name = (email or '').split('@')[0].lower()
    password_lower = (password or '').lower()

    checks = [
        (len(password or '') >= PASSWORD_MIN_LENGTH, f'Password must be at least {PASSWORD_MIN_LENGTH} characters long.'),
        (re.search(r'[A-Z]', password or '') is not None, 'Password must contain at least one uppercase letter.'),
        (re.search(r'[a-z]', password or '') is not None, 'Password must contain at least one lowercase letter.'),
        (re.search(r'\d', password or '') is not None, 'Password must contain at least one number.'),
        (re.search(r'[^A-Za-z0-9]', password or '') is not None, 'Password must contain at least one special character.'),
    ]
    for passed, message in checks:
        if not passed:
            return False, message
    if username and username in password_lower:
        return False, 'Password should not contain your username.'
    if email_name and len(email_name) > 2 and email_name in password_lower:
        return False, 'Password should not contain your email name.'
    common_passwords = {'password', 'password123', 'admin123', 'qwerty123', '12345678', 'cropai123'}
    if password_lower in common_passwords:
        return False, 'Please choose a less common password.'
    return True, ''

def secure_hash_password(password):
    return generate_password_hash(password, method='pbkdf2:sha256:1000000', salt_length=16)


def get_status(value, min_val, max_val):
    if value < min_val:
        return 'Low', 'Needs Improvement'
    if value > max_val:
        return 'High', 'Needs Improvement'
    return 'Good', 'Suitable'

def build_recommendation_explanation(crop_key, inputs):
    info = crop_info.get(crop_key, {})
    profile = info.get('dataset_profile') or {}
    explanation = []
    for feature, value in inputs.items():
        stats = profile.get(feature)
        if stats:
            min_val, max_val = float(stats['min']), float(stats['max'])
            status, remark = get_status(float(value), min_val, max_val)
            explanation.append({
                'parameter': feature,
                'label': {'N':'Nitrogen','P':'Phosphorus','K':'Potassium','temperature':'Temperature','humidity':'Humidity','ph':'Soil pH','rainfall':'Rainfall'}.get(feature, feature),
                'input': round(float(value), 2),
                'range': f"{min_val:g} - {max_val:g} {stats.get('unit','')}",
                'status': status,
                'remark': remark
            })
    return explanation

def build_fertilizer_advice(N, P, K, ph):
    advice = []
    if N < 45:
        advice.append('Nitrogen is low: apply compost, farmyard manure, green manure, or urea in recommended split doses.')
    elif N > 110:
        advice.append('Nitrogen is high: avoid extra urea because excess nitrogen may increase pest and disease attack.')
    else:
        advice.append('Nitrogen level is balanced: maintain with organic manure and avoid unnecessary chemical application.')
    if P < 35:
        advice.append('Phosphorus is low: use DAP/SSP or bone meal according to local agricultural recommendation.')
    elif P > 100:
        advice.append('Phosphorus is high: reduce phosphate fertilizer and focus on balanced organic matter.')
    else:
        advice.append('Phosphorus level is suitable for root growth and early crop development.')
    if K < 35:
        advice.append('Potassium is low: apply muriate of potash or ash/compost sources where suitable.')
    elif K > 150:
        advice.append('Potassium is high: avoid additional potash and monitor nutrient balance.')
    else:
        advice.append('Potassium level is suitable for crop strength, disease tolerance, and yield quality.')
    if ph < 5.8:
        advice.append('Soil is acidic: add agricultural lime gradually and increase organic matter.')
    elif ph > 7.8:
        advice.append('Soil is alkaline: add compost/organic matter and avoid over-liming.')
    else:
        advice.append('Soil pH is within a generally suitable range for many crops.')
    return advice

def build_irrigation_advice(crop_key, rainfall, humidity):
    info = crop_info.get(crop_key, {})
    water = info.get('water', 'Moderate irrigation is required based on field moisture.')
    advice = [water]
    if rainfall < 70:
        advice.append('Rainfall is low: plan regular irrigation and use mulching to reduce moisture loss.')
    elif rainfall > 220:
        advice.append('Rainfall is high: improve drainage and avoid waterlogging except for water-loving crops such as rice.')
    else:
        advice.append('Rainfall is moderate: irrigate only when the top soil becomes dry.')
    if humidity > 85:
        advice.append('Humidity is high: keep spacing and airflow proper to reduce fungal disease risk.')
    elif humidity < 35:
        advice.append('Humidity is low: monitor wilting and irrigate during morning/evening hours.')
    return advice

def build_crop_calendar(crop_key):
    info = crop_info.get(crop_key, {})
    return {
        'season': info.get('season', 'Suitable season depends on local climate'),
        'sowing': 'Prepare land, test soil, select healthy seed/seedlings, and sow at recommended spacing.',
        'fertilizer_period': 'Apply organic manure before planting and split chemical fertilizers during early and active growth stages.',
        'growth_duration': info.get('growth_duration', 'Varies by crop variety and local condition'),
        'harvest': info.get('harvest', 'Harvest at full maturity for better quality and storage life.')
    }

def build_disease_tips(crop_key):
    info = crop_info.get(crop_key, {})
    issues = info.get('common_issues', ['Leaf spot', 'Root rot', 'Aphids'])
    return [{'disease': issue, 'prevention': 'Use clean seed, balanced fertilizer, good drainage, field sanitation, and monitor plants regularly.'} for issue in issues]

# -------------------- Routes --------------------
@app.route('/')
def home():
    user_stats = build_user_dashboard_stats(current_user) if current_user.is_authenticated else None
    return render_template('index.html', crops=crop_info, user_stats=user_stats)

def build_user_dashboard_stats(user):
    if not user or not user.is_authenticated:
        return None
    recent_predictions = Prediction.query.filter_by(user_id=user.id).order_by(Prediction.created_at.desc()).limit(6).all()
    total_predictions = Prediction.query.filter_by(user_id=user.id).count()
    saved_plans = SavedCropPlan.query.filter_by(user_id=user.id).order_by(SavedCropPlan.created_at.desc()).limit(6).all()
    all_predictions = Prediction.query.filter_by(user_id=user.id).all()
    avg_confidence = 0
    if all_predictions:
        avg_confidence = round(sum(float(p.confidence or 0) for p in all_predictions) / len(all_predictions), 1)
    crop_counter = Counter([p.predicted_crop for p in all_predictions])
    top_crop = crop_counter.most_common(1)[0][0] if crop_counter else None
    return {
        'total_predictions': total_predictions,
        'recent_predictions': recent_predictions,
        'last_prediction': recent_predictions[0] if recent_predictions else None,
        'saved_plans': saved_plans,
        'saved_count': SavedCropPlan.query.filter_by(user_id=user.id).count(),
        'avg_confidence': avg_confidence,
        'top_crop': top_crop
    }

@app.route('/dashboard')
@login_required
def user_dashboard():
    stats = build_user_dashboard_stats(current_user)
    predictions = Prediction.query.filter_by(user_id=current_user.id).order_by(Prediction.created_at.desc()).limit(12).all()
    saved_plans = SavedCropPlan.query.filter_by(user_id=current_user.id).order_by(SavedCropPlan.created_at.desc()).limit(8).all()
    return render_template('dashboard.html', stats=stats, predictions=predictions, saved_plans=saved_plans, crops=crop_info)

@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('home'))
    if request.method == 'POST':
        username = (request.form.get('username') or '').strip()
        password = request.form.get('password') or ''
        user = User.query.filter(User.username.ilike(username)).first()
        if user and check_password_hash(user.password_hash, password):
            login_user(user)
            flash('Logged in successfully!', 'success')
            return redirect(url_for('admin_dashboard' if user.is_admin else 'user_dashboard'))
        else:
            flash('Invalid username or password', 'danger')
    return render_template('login.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if current_user.is_authenticated:
        return redirect(url_for('home'))
    if request.method == 'POST':
        username = (request.form.get('username') or '').strip()
        email = (request.form.get('email') or '').strip().lower()
        password = request.form.get('password') or ''
        confirm = request.form.get('confirm_password') or ''
        password_ok, password_message = validate_password_strength(password, username, email)
        
        if not username or not email or not password:
            flash('All fields are required', 'danger')
        elif not re.match(r'^[A-Za-z0-9_.-]{3,30}$', username):
            flash('Username must be 3-30 characters and can contain letters, numbers, dot, underscore, or hyphen only.', 'danger')
        elif not re.match(r'^[^@\s]+@[^@\s]+\.[^@\s]+$', email):
            flash('Please enter a valid email address.', 'danger')
        elif password != confirm:
            flash('Passwords do not match', 'danger')
        elif not password_ok:
            flash(password_message, 'danger')
        elif User.query.filter(User.username.ilike(username)).first():
            flash('Username already exists', 'danger')
        elif User.query.filter(User.email.ilike(email)).first():
            flash('Email already registered', 'danger')
        else:
            hashed = secure_hash_password(password)
            new_user = User(username=username, email=email, password_hash=hashed)
            db.session.add(new_user)
            db.session.commit()
            flash('Account created! You can now log in.', 'success')
            return redirect(url_for('login'))
    return render_template('signup.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash('You have been logged out.', 'info')
    return redirect(url_for('home'))

@app.route('/profile')
@login_required
def profile():
    stats = build_user_dashboard_stats(current_user)
    return render_template('profile.html', user=current_user, stats=stats)

# -------------------- Admin Routes --------------------
@app.route('/admin')
@login_required
@admin_required
def admin_dashboard():
    user_count = User.query.count()
    admin_count = User.query.filter_by(is_admin=True).count()
    pred_count = Prediction.query.count()
    recent_predictions = Prediction.query.order_by(Prediction.created_at.desc()).limit(8).all()
    latest_users = User.query.order_by(User.created_at.desc()).limit(6).all()
    crop_count = len(crop_info)
    crop_counter = Counter([p.predicted_crop for p in Prediction.query.all()])
    crop_stats = crop_counter.most_common(8)
    most_crop = crop_stats[0][0].title() if crop_stats else 'No data yet'
    return render_template('admin_dashboard.html', 
                           user_count=user_count,
                           admin_count=admin_count,
                           pred_count=pred_count,
                           crop_count=crop_count,
                           recent_predictions=recent_predictions,
                           latest_users=latest_users,
                           crop_stats=crop_stats,
                           most_crop=most_crop)

@app.route('/admin/users')
@login_required
@admin_required
def admin_users():
    users = User.query.all()
    return render_template('admin_users.html', users=users)

@app.route('/admin/predictions')
@login_required
@admin_required
def admin_predictions():
    predictions = Prediction.query.order_by(Prediction.created_at.desc()).all()
    return render_template('admin_predictions.html', predictions=predictions)

@app.route('/admin/user/<int:user_id>/delete', methods=['POST'])
@login_required
@admin_required
def admin_delete_user(user_id):
    user = User.query.get_or_404(user_id)
    if user.id == current_user.id:
        flash('You cannot delete yourself!', 'danger')
    else:
        # Delete all predictions of this user first
        Prediction.query.filter_by(user_id=user.id).delete()
        SavedCropPlan.query.filter_by(user_id=user.id).delete()
        db.session.delete(user)
        db.session.commit()
        flash(f'User {user.username} and their predictions have been deleted.', 'success')
    return redirect(url_for('admin_users'))

@app.route('/admin/user/<int:user_id>/clear_predictions', methods=['POST'])
@login_required
@admin_required
def admin_clear_user_predictions(user_id):
    user = User.query.get_or_404(user_id)
    count = Prediction.query.filter_by(user_id=user.id).delete()
    db.session.commit()
    flash(f'Removed {count} prediction record(s) for {user.username}.', 'success')
    return redirect(url_for('admin_users'))

@app.route('/admin/prediction/<int:prediction_id>/delete', methods=['POST'])
@login_required
@admin_required
def admin_delete_prediction(prediction_id):
    prediction = Prediction.query.get_or_404(prediction_id)
    crop_name = prediction.predicted_crop
    db.session.delete(prediction)
    db.session.commit()
    flash(f'Removed prediction record for {crop_name}.', 'success')
    return redirect(url_for('admin_predictions'))

@app.route('/admin/predictions/clear', methods=['POST'])
@login_required
@admin_required
def admin_clear_all_predictions():
    count = Prediction.query.delete()
    db.session.commit()
    flash(f'Removed {count} total prediction record(s).', 'success')
    return redirect(url_for('admin_predictions'))

@app.route('/predict', methods=['POST'])
@login_required
def predict():
    try:
        data = request.json
        N = float(data['N']); P = float(data['P']); K = float(data['K'])
        temperature = float(data['temperature']); humidity = float(data['humidity'])
        ph = float(data['ph']); rainfall = float(data['rainfall'])
        
        # Validation
        if not (0 <= N <= 140):
            return jsonify({'error': 'Nitrogen out of range (0-140)'}), 400
        if not (5 <= P <= 145):
            return jsonify({'error': 'Phosphorus out of range (5-145)'}), 400
        if not (5 <= K <= 205):
            return jsonify({'error': 'Potassium out of range (5-205)'}), 400
        if not (8 <= temperature <= 44):
            return jsonify({'error': 'Temperature out of range (8-44°C)'}), 400
        if not (14 <= humidity <= 100):
            return jsonify({'error': 'Humidity out of range (14-100%)'}), 400
        if not (3.5 <= ph <= 10):
            return jsonify({'error': 'pH out of range (3.5-10)'}), 400
        if not (20 <= rainfall <= 300):
            return jsonify({'error': 'Rainfall out of range (20-300 mm)'}), 400
        
        features = engineer_features(N, P, K, temperature, humidity, ph, rainfall)
        features_scaled = (features - mean_values) / std_values
        features_scaled = features_scaled.reshape(1, -1)
        
        prediction = model.predict(features_scaled)[0]
        
        # Calculate probabilities
        try:
            probabilities = model.predict_proba(features_scaled)[0]
        except:
            probabilities = np.zeros(22)
            probabilities[prediction] = 0.95
            remaining = 0.05 / 21
            for i in range(22):
                if i != prediction:
                    probabilities[i] = remaining
        
        top_indices = np.argsort(probabilities)[-5:][::-1]
        top_predictions = []
        for idx in top_indices:
            crop_name = reverse_mapping.get(idx, f"crop_{idx}")
            crop_info_item = crop_info.get(crop_name, {})
            top_predictions.append({
                'crop': crop_name,
                'crop_name': crop_info_item.get('name', crop_name.title()),
                'icon': crop_info_item.get('icon', '🌱'),
                'probability': float(probabilities[idx] * 100)
            })
        
        best_crop = reverse_mapping.get(prediction, f"crop_{prediction}")
        best_crop_info = crop_info.get(best_crop, {})
        
        # Save prediction to database
        pred = Prediction(
            user_id=current_user.id,
            N=N, P=P, K=K,
            temperature=temperature,
            humidity=humidity,
            ph=ph,
            rainfall=rainfall,
            predicted_crop=best_crop,
            confidence=float(probabilities[prediction] * 100)
        )
        db.session.add(pred)
        db.session.commit()
        
        input_conditions = {
            'N': N, 'P': P, 'K': K,
            'temperature': temperature,
            'humidity': humidity,
            'ph': ph,
            'rainfall': rainfall
        }
        response = {
            'success': True,
            'prediction': best_crop,
            'crop_name': best_crop_info.get('name', best_crop.title()),
            'icon': best_crop_info.get('icon', '🌱'),
            'description': best_crop_info.get('description', ''),
            'color': best_crop_info.get('color', '#4CAF50'),
            'details': best_crop_info,
            'confidence': float(probabilities[prediction] * 100),
            'top_predictions': top_predictions,
            'input_conditions': input_conditions,
            'explanation': build_recommendation_explanation(best_crop, input_conditions),
            'fertilizer_advice': build_fertilizer_advice(N, P, K, ph),
            'irrigation_advice': build_irrigation_advice(best_crop, rainfall, humidity),
            'crop_calendar': build_crop_calendar(best_crop),
            'disease_tips': build_disease_tips(best_crop)
        }
        return jsonify(response)
        
    except Exception as e:
        print(f"Error in predict route: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/save-plan', methods=['POST'])
@login_required
def save_plan():
    data = request.json or {}
    crop_name = (data.get('crop') or '').strip().lower()
    if not crop_name or crop_name not in crop_info:
        return jsonify({'success': False, 'error': 'Invalid crop selected.'}), 400

    latest_prediction = Prediction.query.filter_by(user_id=current_user.id, predicted_crop=crop_name).order_by(Prediction.created_at.desc()).first()
    exists = SavedCropPlan.query.filter_by(user_id=current_user.id, crop_name=crop_name).first()
    if exists:
        return jsonify({'success': True, 'message': 'Crop plan is already saved. Open Saved Plans to view it.', 'redirect': url_for('saved_plans')})

    info = crop_info.get(crop_name, {})
    fertilizer = build_fertilizer_advice(
        latest_prediction.N if latest_prediction else 0,
        latest_prediction.P if latest_prediction else 0,
        latest_prediction.K if latest_prediction else 0,
        latest_prediction.ph if latest_prediction else 7
    )
    irrigation = build_irrigation_advice(
        crop_name,
        latest_prediction.rainfall if latest_prediction else 0,
        latest_prediction.humidity if latest_prediction else 0
    )
    plan = SavedCropPlan(
        user_id=current_user.id,
        crop_name=crop_name,
        N=latest_prediction.N if latest_prediction else None,
        P=latest_prediction.P if latest_prediction else None,
        K=latest_prediction.K if latest_prediction else None,
        temperature=latest_prediction.temperature if latest_prediction else None,
        humidity=latest_prediction.humidity if latest_prediction else None,
        ph=latest_prediction.ph if latest_prediction else None,
        rainfall=latest_prediction.rainfall if latest_prediction else None,
        confidence=latest_prediction.confidence if latest_prediction else None,
        fertilizer_advice=json.dumps(fertilizer),
        irrigation_advice=json.dumps(irrigation),
        crop_calendar=json.dumps(build_crop_calendar(crop_name)),
        disease_tips=json.dumps(build_disease_tips(crop_name)),
        note=f"Saved plan for {info.get('name', crop_name.title())}"
    )
    db.session.add(plan)
    db.session.commit()
    return jsonify({'success': True, 'message': f"{info.get('name', crop_name.title())} plan saved. View it from Saved Plans.", 'redirect': url_for('saved_plans')})

def safe_json_loads(value, fallback):
    try:
        return json.loads(value) if value else fallback
    except Exception:
        return fallback

@app.route('/saved-plans')
@login_required
def saved_plans():
    plans = SavedCropPlan.query.filter_by(user_id=current_user.id).order_by(SavedCropPlan.created_at.desc()).all()
    for plan in plans:
        plan.fertilizer_list = safe_json_loads(plan.fertilizer_advice, [])
        plan.irrigation_list = safe_json_loads(plan.irrigation_advice, [])
        plan.calendar_data = safe_json_loads(plan.crop_calendar, {})
        plan.disease_list = safe_json_loads(plan.disease_tips, [])
    return render_template('saved_plans.html', plans=plans, crops=crop_info)

@app.route('/saved-plan/<int:plan_id>/delete', methods=['POST'])
@login_required
def delete_saved_plan(plan_id):
    plan = SavedCropPlan.query.filter_by(id=plan_id, user_id=current_user.id).first_or_404()
    db.session.delete(plan)
    db.session.commit()
    flash('Saved crop plan removed successfully.', 'success')
    return redirect(url_for('saved_plans'))

@app.route('/crop/<crop_name>')
def crop_detail(crop_name):
    crop_key = (crop_name or '').strip().lower()
    if crop_key not in crop_info:
        flash('Crop information not found.', 'danger')
        return redirect(url_for('home') + '#crops')
    return render_template('crop_detail.html', crop_key=crop_key, crop=crop_info[crop_key])

@app.route('/api/crops', methods=['GET'])
def get_crops():
    crops_list = []
    for crop_id, info in crop_info.items():
        crop_item = {'id': crop_id}
        crop_item.update(info)
        crops_list.append(crop_item)
    return jsonify(crops_list)

@app.route('/api/feature-ranges', methods=['GET'])
def get_feature_ranges():
    ranges = {
        'N': {'min': 0, 'max': 140, 'default': 50},
        'P': {'min': 5, 'max': 145, 'default': 50},
        'K': {'min': 5, 'max': 205, 'default': 50},
        'temperature': {'min': 8, 'max': 44, 'default': 25},
        'humidity': {'min': 14, 'max': 100, 'default': 70},
        'ph': {'min': 3.5, 'max': 10, 'default': 6.5},
        'rainfall': {'min': 20, 'max': 300, 'default': 100}
    }
    return jsonify(ranges)

if __name__ == '__main__':
    with app.app_context():
        db.create_all()
        default_admin_username = os.environ.get('ADMIN_USERNAME', 'admin')
        default_admin_email = os.environ.get('ADMIN_EMAIL', 'admin@example.com')
        default_admin_password = os.environ.get('ADMIN_PASSWORD', 'Admin@12345')
        admin_user = User.query.filter_by(is_admin=True).first()
        if not admin_user:
            admin = User(username=default_admin_username, email=default_admin_email,
                         password_hash=secure_hash_password(default_admin_password), is_admin=True)
            db.session.add(admin)
            db.session.commit()
            print(f"Default admin created: {default_admin_username} / {default_admin_password}")
        elif check_password_hash(admin_user.password_hash, 'admin123'):
            admin_user.password_hash = secure_hash_password(default_admin_password)
            db.session.commit()
            print(f"Weak default admin password updated. Use: {default_admin_username} / {default_admin_password}")
    print("Starting Flask server on http://127.0.0.1:5000")
    app.run(debug=True, host='127.0.0.1', port=5000)