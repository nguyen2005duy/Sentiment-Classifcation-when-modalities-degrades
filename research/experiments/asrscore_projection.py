from babble_features import b,ref,np,root
tx=[]
ids,ds,label,emo,group,fit,cal,val,test,*_=b.load_data(text_transform=tx)
for ix,k in [(fit,'fit_ids'),(cal,'calibration_ids'),(val,'validation_ids'),(test,'sample_id')]:
    np.testing.assert_array_equal(ids[ix],ref[k])
sc,pc=tx
assert not pc.whiten
np.savez(root/'experiments/asrscore/transform.npz',mean=sc.mean_,scale=sc.scale_,pc=pc.components_,center=pc.mean_)
print('verified',len(fit))
