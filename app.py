import flask
from flask import request, send_from_directory
from recommender import pickle_files_saving
import pickle
from utilities import get_top_recommendations
import pandas as pd
import numpy as np
import os
from pathlib import Path

app = flask.Flask(__name__, static_folder='static', static_url_path='')
app.config["DEBUG"] = True

# Load data once
def load_data():
    df = pd.read_csv("processed.csv")
    return df

def get_product_lookup(df):
    """Build product_id -> {name, price} lookup from first occurrence"""
    product_cols = ['product_id', 'product_name', 'gross_price']
    if all(c in df.columns for c in product_cols):
        df_ = df.drop_duplicates('product_id').copy()
        df_['product_id'] = df_['product_id'].astype(str)
        lookup = df_.set_index('product_id')[['product_name', 'gross_price']].to_dict('index')
        return lambda pid: lookup.get(str(pid), {'product_name': f'Product {pid}', 'gross_price': 0})
    return lambda pid: {'product_name': f'Product {pid}', 'gross_price': 0}

def load_models():
    if any(f.endswith(".pkl") for f in os.listdir(".")):
        with open('svd_model.pkl', 'rb') as f:
            svd = pickle.load(f)
        with open('tfidf_model.pkl', 'rb') as f:
            tfidf = pickle.load(f)
        with open('cosine_sim_model.pkl', 'rb') as f:
            cosine_sim = pickle.load(f)
        return svd, tfidf, cosine_sim
    return pickle_files_saving()

@app.route('/api/customers', methods=['GET'])
def api_customers():
    try:
        df = load_data()
        df = df.astype({'customer_no': 'int'})
        customers = df.drop_duplicates('customer_no')[['customer_no', 'customer_name', 'customer_email']].to_dict('records')
        return flask.jsonify(customers)
    except Exception as e:
        return flask.jsonify({'error': str(e)}), 500

@app.route('/api/recommendations', methods=['GET'])
def api_recommendations():
    user_id = request.args.get('user_id')
    if not user_id:
        return flask.jsonify({'error': 'user_id is required'}), 400
    try:
        svd, tfidf, cosine_sim = load_models()
        df = load_data()
        lookup = get_product_lookup(df)
        recommendations = get_top_recommendations(df, svd, cosine_sim, customer_id=user_id, N=10)
        def enrich(pid):
            info = lookup(pid)
            return {'id': pid, 'name': info['product_name'], 'price': float(info['gross_price'])}
        return flask.jsonify({
            'recommended': [enrich(p) for p in recommendations['recommended']],
            'similar': [enrich(p) for p in recommendations['similar']]
        })
    except Exception as e:
        return flask.jsonify({'error': str(e)}), 500

@app.route('/')
def run():
    user_id = request.args.get('user_id')
    if user_id:
        return api_recommendations()
    return send_from_directory('.', 'index.html')

if __name__ == "__main__":
    app.run()
