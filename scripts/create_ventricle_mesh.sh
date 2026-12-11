name=$1
edge_length=$2

echo $name
if [ -z "$name" ]; then
    echo "Please provide a name for the mesh."
    exit 1
fi

echo $edge_length
if [ -z "$edge_length" ]; then
    echo "Please provide an edge length for the mesh."
    exit 1
fi

echo "\nCreating (smooth) ventricle mesh for $name"
start=`date +%s`
python ./create_mesh.py ../geometries/standard_ventricle_smooth.stl tmp-$name --edge-length-r $edge_length
end=`date +%s`
if [ $? -ne 0 ]; then
    echo "Error: Mesh creation failed."
    exit 1
else
    runtime=$((end-start))
    echo " - Mesh creation completed successfully, in $runtime seconds."
fi


echo "\nMatching size and poisition to Halvors meshes"
start=`date +%s`
python ./match_mesh.py ./tmp-$name ../geometries/ventricles/ventricles_4.xdmf --output $name
end=`date +%s`
if [ $? -ne 0 ]; then
    echo "Error: Mesh matching failed."
    exit 1
else
    runtime=$((end-start))
    echo " - Mesh matching completed successfully, in $runtime seconds."
    rm ./tmp-$name
    rm ./tmp-*.h5
fi

echo
python check_mesh.py $name
