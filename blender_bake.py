# blender_bake.py
# Headless Blender script: bake diffuse texture from source -> target mesh
# Called from app.py like:
#   blender -b -P blender_bake.py -- --source_mesh ... --target_mesh ... --out_glb ...

import bpy, sys, argparse, os
from mathutils import Vector

def parse_args():
    argv = sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--source_mesh", required=True)
    ap.add_argument("--target_mesh", required=True)
    ap.add_argument("--out_glb", required=True)
    ap.add_argument("--img_size", type=int, default=2048)
    return ap.parse_args(argv)

def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)

def import_any(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".obj":
        bpy.ops.import_scene.obj(filepath=path)
    elif ext in [".glb", ".gltf"]:
        bpy.ops.import_scene.gltf(filepath=path)
    else:
        raise RuntimeError(f"Unsupported mesh format: {ext}")
    return [obj for obj in bpy.context.selected_objects]

def get_mesh(obj_list):
    for o in obj_list:
        if o.type == 'MESH':
            return o
    for o in bpy.context.scene.objects:
        if o.type == 'MESH':
            return o
    raise RuntimeError("No mesh object found.")

def center_and_scale(objects):
    allv=[]
    for o in objects:
        if o.type!='MESH': continue
        allv.extend([o.matrix_world @ v.co for v in o.data.vertices])
    if not allv: return
    minv = Vector((min(v.x for v in allv), min(v.y for v in allv), min(v.z for v in allv)))
    maxv = Vector((max(v.x for v in allv), max(v.y for v in allv), max(v.z for v in allv)))
    center=(minv+maxv)*0.5; size=max((maxv-minv))
    scale=1.0/max(size.x,size.y,size.z)
    for o in objects:
        if o.type=='MESH':
            o.location-=center
            o.scale*=scale
    bpy.context.view_layer.update()

def prepare_target_mat(obj,img_size):
    mat=bpy.data.materials.new("BakeMat"); mat.use_nodes=True
    nt=mat.node_tree; nt.nodes.clear()
    out=nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf=nt.nodes.new("ShaderNodeBsdfPrincipled")
    tex=nt.nodes.new("ShaderNodeTexImage")
    img=bpy.data.images.new("BakedDiffuse",width=img_size,height=img_size)
    tex.image=img
    nt.links.new(bsdf.outputs["BSDF"],out.inputs["Surface"])
    nt.links.new(tex.outputs["Color"],bsdf.inputs["Base Color"])
    obj.data.materials.clear(); obj.data.materials.append(mat)
    bpy.context.view_layer.objects.active=obj
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.uv.smart_project(island_margin=0.02)
    bpy.ops.object.mode_set(mode="OBJECT")
    nt.nodes.active=tex
    return img

def main():
    args=parse_args(); clear_scene()
    src_objs=import_any(args.source_mesh)
    tgt_objs=import_any(args.target_mesh)
    src=get_mesh(src_objs); tgt=get_mesh(tgt_objs)
    center_and_scale([src,tgt])
    bpy.context.scene.render.engine="CYCLES"
    bpy.context.scene.cycles.device="CPU"
    baked_img=prepare_target_mat(tgt,args.img_size)
    for o in bpy.context.selected_objects: o.select_set(False)
    tgt.select_set(True); src.select_set(True)
    bpy.context.view_layer.objects.active=tgt
    bpy.context.scene.cycles.bake_type='DIFFUSE'
    bpy.context.scene.render.bake.use_pass_direct=False
    bpy.context.scene.render.bake.use_pass_indirect=False
    bpy.ops.object.bake(type='DIFFUSE',use_selected_to_active=True,cage_extrusion=0.02)
    baked_img.pack()
    bpy.ops.export_scene.gltf(filepath=args.out_glb,export_format='GLB')

if __name__=="__main__": main()
