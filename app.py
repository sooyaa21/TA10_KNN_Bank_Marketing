
from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Memuat model KNN dan preprocessing
model = joblib.load('knn_model.pkl')
scaler = joblib.load('scaler.pkl')
feature_columns = joblib.load('feature_columns.pkl')


@app.route('/', methods=['GET', 'POST'])
def index():
    hasil = None
    detail = None
    status = None
    form_data = {}

    if request.method == 'POST':
        try:
            form_data = request.form.to_dict()

            # Mengambil data pelanggan
            data = {
                'age': int(request.form['age']),
                'job': request.form['job'],
                'marital': request.form['marital'],
                'education': request.form['education'],
                'balance': float(request.form['balance']),
                'housing': request.form['housing'],
                'loan': request.form['loan'],
                'campaign': int(request.form['campaign']),
                'pdays': int(request.form['pdays']),
                'previous': int(request.form['previous']),
                'poutcome': request.form['poutcome']
            }

            # Mengubah data menjadi DataFrame
            df = pd.DataFrame([data])

            # Encoding kategori sesuai proses training
            df = pd.get_dummies(df, dtype=int)

            # Menyesuaikan urutan dan jumlah fitur
            df = df.reindex(
                columns=feature_columns,
                fill_value=0
            )

            # Normalisasi data
            data_scaled = scaler.transform(df)

            # Prediksi menggunakan KNN
            prediksi = model.predict(data_scaled)[0]

            if prediksi == 1:
                hasil = 'Berlangganan Deposito'
                detail = (
                    'Pelanggan diprediksi berpotensi '
                    'berlangganan deposito.'
                )
                status = 'success'
            else:
                hasil = 'Tidak Berlangganan Deposito'
                detail = (
                    'Pelanggan diprediksi tidak berpotensi '
                    'berlangganan deposito.'
                )
                status = 'warning'

        except Exception as e:
            hasil = 'Terjadi Kesalahan'
            detail = str(e)
            status = 'error'

    return render_template(
        'index.html',
        hasil=hasil,
        detail=detail,
        status=status,
        form_data=form_data
    )


if __name__ == '__main__':
    app.run(debug=True)
