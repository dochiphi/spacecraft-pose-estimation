
import open3d as o3d, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

cloud=np.asarray(o3d.io.read_point_cloud('fig_target_cloud.ply').points)
pnp=np.asarray(o3d.io.read_point_cloud('fig_mesh_pnp.ply').points)
ref=np.asarray(o3d.io.read_point_cloud('fig_mesh_refined.ply').points)

allp=np.vstack([cloud,pnp,ref])
lim=[(allp[:,i].min(),allp[:,i].max()) for i in range(3)]
ELEV,AZIM=20,-45   # isometric-style, all three axes visible

def panel(mesh, col, title, fname):
    fig=plt.figure(figsize=(7,7)); ax=fig.add_subplot(111,projection='3d')
    ax.scatter(cloud[:,0],cloud[:,1],cloud[:,2],s=3,c='0.6',label='observed depth',depthshade=False)
    ax.scatter(mesh[:,0],mesh[:,1],mesh[:,2],s=3,c=col,label=title.split(':')[0],depthshade=False)
    for i,(lo,hi) in enumerate(lim):
        [ax.set_xlim,ax.set_ylim,ax.set_zlim][i](lo,hi)
    try: ax.set_box_aspect((1,1,1))   # equal aspect so it isn't distorted
    except Exception: pass
    ax.view_init(elev=ELEV,azim=AZIM); ax.set_title(title); ax.legend(loc='upper right')
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    plt.tight_layout(); plt.savefig(fname,dpi=130); plt.close()

panel(pnp,'red','Before: mesh at PnP pose','fig_before.png')
panel(ref,'green','After: mesh at refined pose','fig_after.png')
print('wrote fig_before.png and fig_after.png')
