cd "/home/hayagjey/Desktop/INR_CFPs/INR_main/PCA_assets"
for k in {1..50}; do
    echo "Running with k=$k"
    /home/hayagjey/Desktop/INR_CFPs/INR_main/venv/bin/python /home/hayagjey/Desktop/INR_CFPs/INR_main/pyscripts/weightspace_PCA.py --k $k
    mv testfeaturevectors_pls_mlpMetrics.txt "./PLS Sweep/$k"
done

