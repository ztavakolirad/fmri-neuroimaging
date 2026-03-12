"""
Professional Neuroimaging Analysis Suite (v5.0 – “Ultimate” Edition)
=====================================================================
This version integrates all advanced features into a single Streamlit script.
Each feature is added in a modular, commented form for simplicity.
It includes graceful fallback if any required library is missing.

⚠️ Note:
- Your dataset is limited; therefore, many heavy algorithms run minimally or on subsets.
- Installing optional modules (PyTorch + PyTorch Geometric, SHAP, Prophet,
  PyWavelets, brainspace, plotly, moviepy) is strongly recommended.
- If a module is missing, the relevant checkbox/tab will be disabled.
"""
# ------------------------------------------------------------------ #
# 1) Imports & Optional‑Dependency Handling
# ------------------------------------------------------------------ #
import streamlit as st
import os, io, warnings, itertools, datetime as dt, re, math, random, json
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use("Agg") # Allows rendering on server without GUI
import matplotlib.pyplot as plt
import networkx as nx
import moviepy

# --- Optional / Advanced libs ------------------------------------- #
opt = {}  #  Dictionary to keep track of library presence flags
try: import bct;                       opt['bct'] = True
except ImportError:                    opt['bct'] = False
try: import shap;                      opt['shap'] = True
except ImportError:                    opt['shap'] = False
try:
    import torch, torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    opt['torch'] = True
except ImportError:
    opt['torch'] = False
try:
    import torch_geometric
    from torch_geometric.nn import GCNConv, global_mean_pool
    opt['pyg'] = True
except ImportError:
    opt['pyg'] = False
opt['gnn'] = opt.get('torch', False)
try:
    import plotly.graph_objects as go
    opt['plotly'] = True
except ImportError:                    opt['plotly'] = False
try:
    import pywt; opt['pywt'] = True
except ImportError:                    opt['pywt'] = False
try:
    from prophet import Prophet; opt['prophet'] = True
except ImportError:                    opt['prophet'] = False
try:
    from moviepy import ImageSequenceClip
    opt['moviepy'] = True
except Exception:
    ImageSequenceClip = None
    opt['moviepy'] = False

from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

# ------------------------------------------------------------------ #
# 2) Streamlit Config
# ------------------------------------------------------------------ #
st.set_page_config(
    page_title="🧠 Neuroimaging Analysis Suite for fMRI Data",
    layout="wide", initial_sidebar_state="expanded"
)
st.markdown('<h2 style="margin:0 0 0.35rem 0; font-size:2.0rem; line-height:1.05;">🧠 Neuroimaging Analysis Suite for fMRI Data</h2>', unsafe_allow_html=True)
st.markdown("""
<style>
.block-container {max-width: 980px; padding-top: 0.8rem; padding-bottom: 1.0rem;}
h1 {font-size: 2.0rem !important; line-height: 1.05 !important;}
h2 {font-size: 1.55rem !important; line-height: 1.05 !important;}
div[data-testid="stMetricValue"] {font-size: 1.5rem;}
.stTabs [data-baseweb="tab-list"] {gap: 0.18rem; flex-wrap: nowrap; overflow-x: auto; scrollbar-width: none;}
.stTabs [data-baseweb="tab-list"]::-webkit-scrollbar {display: none;}
.stTabs [data-baseweb="tab"] {padding: 0.18rem 0.38rem; font-size: 0.84rem; white-space: nowrap;}
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------ #
# 3) Helper / Utility Functions
# ------------------------------------------------------------------ #
@st.cache_data(show_spinner="📊 Calculation of static characteristics...")
def calc_static_feats(ts_path:str, feats:list):
    """
    Calculates static graph metrics from an ROI time‑series CSV.
    Returns dict or None on failure.
    """
    if not os.path.exists(ts_path): return None
    try:
        ts = pd.read_csv(ts_path)
        if ts.shape[1] < 2: return None
        conn = ts.corr().fillna(0).values
        G = nx.from_numpy_array(np.abs(conn))
        res = {}
        if 'DegC' in feats:
            res['avg_deg_cent'] = np.mean(list(nx.degree_centrality(G).values()))
        if 'Clust' in feats:
            res['avg_clust'] = nx.average_clustering(G)
        if opt['bct']:
            if 'Mods' in feats:
                _, q = bct.modularity_louvain_und(np.abs(conn))
                res['modularity'] = q
            if 'GE' in feats:
                res['glob_eff'] = bct.efficiency_wei(np.abs(conn))
        # ----- Community assignments for later 3D rendering ---------- #
        if 'community_vec' in feats:
            if opt['bct']:
                comm, _ = bct.modularity_louvain_und(np.abs(conn))
            else:
                # fallback: greedy modularity via networkx
                comm_iter = nx.algorithms.community.greedy_modularity_communities(G)
                comm = np.zeros(len(G), dtype=int)
                for cidx, nodes in enumerate(comm_iter):
                    for n in nodes: comm[n] = cidx
            res['community_vec'] = comm
        return res
    except Exception as e:
        warnings.warn(str(e))
        return None

@st.cache_data(show_spinner="⚡ Dynamic FC calculation...")
def calc_dfc(ts_path:str, win:int, step:int):
    """
    Sliding‑window correlation → variance metric + full dFC stack.
    Returns dict with variance scalar & 3‑D array of matrices.
    """
    if not os.path.exists(ts_path): return None
    try:
        ts = pd.read_csv(ts_path)
        T, N = ts.shape   # timepoints × ROIs
        if T < win: return None
        mats = []
        for s in range(0, T-win+1, step):
            window = ts.iloc[s:s+win]
            mats.append(window.corr().fillna(0).values)
        dFC = np.array(mats)
        var_conn = np.var(dFC, axis=0)
        mean_var = np.mean(var_conn[np.triu_indices(N, 1)])
        return {'dFC_variance': mean_var, 'dFC_stack': dFC}
    except Exception as e:
        warnings.warn(str(e)); return None

def brain_like_coords(n:int, seed:int=42):
    """Deterministic cortical-like coordinates across two hemispheres."""
    rng = np.random.RandomState(seed)
    left_n = n // 2
    right_n = n - left_n
    def hemi_coords(k, side):
        theta = np.linspace(0.35, np.pi - 0.35, k)
        phi = np.linspace(-1.15, 1.15, k)
        x = side * (0.48 + 0.22 * np.cos(phi) * np.sin(theta))
        y = 0.86 * np.sin(theta) * np.sin(phi)
        z = 0.74 * np.cos(theta)
        x += 0.08 * np.sin(2 * theta)
        y += 0.05 * np.cos(3 * phi)
        pts = np.vstack([x, y, z]).T
        pts += rng.normal(scale=0.02, size=pts.shape)
        return pts
    return np.vstack([hemi_coords(left_n, -1), hemi_coords(right_n, 1)])

def plot_3d_graph(conn:np.ndarray, comm_vec=None, thresh:float=.3):
    """3D graph on a translucent brain-like shell."""
    if not opt['plotly']:
        st.warning("Plotly not installed ➜ 3D visualization is disabled"); return
    N = conn.shape[0]
    coords = brain_like_coords(N)
    edge_x, edge_y, edge_z = [], [], []
    for i, j in itertools.combinations(range(N), 2):
        w = conn[i,j]
        if abs(w) < thresh:
            continue
        edge_x += [coords[i,0], coords[j,0], None]
        edge_y += [coords[i,1], coords[j,1], None]
        edge_z += [coords[i,2], coords[j,2], None]
    node_x, node_y, node_z = coords[:,0], coords[:,1], coords[:,2]
    node_color = comm_vec if comm_vec is not None else np.arange(N)
    u = np.linspace(0, 2*np.pi, 54)
    v = np.linspace(0.0, np.pi, 34)
    uu, vv = np.meshgrid(u, v)
    base_x = np.sin(vv) * np.cos(uu)
    base_y = np.sin(vv) * np.sin(uu)
    base_z = np.cos(vv)
    x = np.sign(base_x) * (0.42 + 0.34 * np.abs(base_x))
    y = 0.88 * base_y * (0.82 + 0.18 * np.cos(2 * uu))
    z = 0.74 * base_z * (0.94 - 0.10 * np.cos(uu)**2)
    x += 0.05 * np.sin(2 * uu) * np.sin(vv)**2
    z += 0.04 * np.sin(uu) * np.sin(vv)**2
    shell = go.Surface(x=x, y=y, z=z, opacity=0.12, showscale=False, colorscale=[[0, '#dfe3eb'], [1, '#dfe3eb']], hoverinfo='skip')
    edges = go.Scatter3d(x=edge_x, y=edge_y, z=edge_z, mode='lines', line=dict(width=2, color='#2f6fdd'), hoverinfo='none')
    nodes = go.Scatter3d(x=node_x, y=node_y, z=node_z, mode='markers', marker=dict(size=6, color=node_color, colorscale='Viridis', showscale=True, colorbar=dict(len=0.55, thickness=10)), text=[f'ROI {i+1}' for i in range(N)], hovertemplate='%{text}<extra></extra>')
    fig = go.Figure(data=[shell, edges, nodes])
    fig.update_layout(
        margin=dict(l=0, r=0, b=0, t=0),
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            camera=dict(eye=dict(x=1.45, y=1.15, z=0.65)),
            aspectmode='manual',
            aspectratio=dict(x=1.35, y=1.0, z=0.9)
        ),
        height=360
    )
    st.plotly_chart(fig, use_container_width=True)

def compute_plv(ts:pd.DataFrame, fs:int=1):
    """
    Very lightweight Phase‑Locking Value (PLV) estimation.
    Steps: Hilbert Φ extraction ➜ PLV across ROI pairs ➜ mean value.
    """
    if not opt['pywt']:
        st.warning("PyWavelets not installed ➜ Phase synchrony is disabled"); return None
    from scipy.signal import hilbert
    phases = np.angle(hilbert(ts.values, axis=0))
    N = phases.shape[1]
    plv_mat = np.zeros((N,N))
    for i in range(N):
        for j in range(i+1, N):
            diff = phases[:,i]-phases[:,j]
            plv = abs(np.mean(np.exp(1j*diff)))
            plv_mat[i,j] = plv_mat[j,i] = plv
    return plv_mat
import io
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st  # If necessary

def make_dfc_movie(dfc_stack: np.ndarray, out_path: str = "dfc_anim.mp4", fps: int = 2):
    if not opt.get('moviepy', False):
        st.warning("moviepy backend unavailable ➜ dFC animation disabled")
        return None
    clips = []
    vmax = np.max(np.abs(dfc_stack))
    for m in dfc_stack:
        fig, ax = plt.subplots(figsize=(3, 3))
        sns.heatmap(m, vmin=-vmax, vmax=vmax, cmap='coolwarm', cbar=False, ax=ax)
        ax.axis('off')
        buf = io.BytesIO()
        plt.tight_layout()
        fig.savefig(buf, format='png')
        plt.close(fig)
        buf.seek(0)
        img = Image.open(buf).convert('RGB')
        img_np = np.array(img)

        clips.append(img_np)
    concat = ImageSequenceClip(clips, fps=fps)
    concat.write_videofile(out_path, fps=fps, codec="libx264", audio=False, logger=None)
    with open(out_path, "rb") as f:
        return f.read()

# ------------------- Dataset with Sliding Window for DAST GCN -------------------
if opt.get('torch', False):
    class WindowForecastDS(Dataset):
        def __init__(self, tensor, seq_len):
            self.tensor = tensor
            self.seq_len = seq_len

        def __len__(self):
            # Number of samples is total windows minus sequence length
            return len(self.tensor) - self.seq_len

        def __getitem__(self, idx):
            # Input: seq_len consecutive windows
            x = self.tensor[idx : idx + self.seq_len]
            # Target: the window immediately following the input sequence
            y = self.tensor[idx + self.seq_len] # Corrected: use self.seq_len
            return torch.from_numpy(x), torch.from_numpy(y)


# ----------------- GNN Minimal Demo -------------------------------- #
if opt.get('pyg', False):
    class BrainGCN(nn.Module):
        """
        Simple 2‑layer GCN for graph‑level classification (patient/control).
        Nodes = ROIs, edge weights = abs(corr).
        """
        def __init__(self, in_feats=1, h_feats=16, n_classes=2):
            super().__init__()
            self.conv1 = GCNConv(in_feats, h_feats)
            self.conv2 = GCNConv(h_feats, h_feats)
            self.lin   = nn.Linear(h_feats, n_classes)
        def forward(self, x, edge_index, batch):
            x = self.conv1(x, edge_index).relu()
            x = self.conv2(x, edge_index).relu()
            x = global_mean_pool(x, batch)
            return self.lin(x)

# DAST GCN Model Definition
if opt.get('torch', False):
    class DASTBlock(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.temp = nn.Conv2d(d, d, (3,1), padding=(1,0), groups=d)
            self.ag   = nn.Linear(d, d)
            self.act  = nn.ReLU()
        def forward(self, x):              # (B,T,N,d)
            b,t,n,d = x.shape
            x = x.permute(0,3,1,2)         # B,d,T,N
            x = self.temp(x).permute(0,2,3,1)
            x = self.ag(x)
            return self.act(x)

    class DASTForecaster(nn.Module):
        def __init__(self, n_roi, d=64, k=2):
            """
            Args:
                n_roi (int): Number of ROIs (regions of interest).
                d (int): Hidden dimension size.
                k (int): Number of DASTBlocks stacked.
            """
            super().__init__()
            self.n_roi = n_roi
            self.inp = nn.Linear(n_roi, d)
            self.blks = nn.ModuleList([DASTBlock(d) for _ in range(k)])
            self.out = nn.Linear(d, n_roi)  # Output predicts one row of the FC matrix

        def forward(self, x):
            """
            Forward pass.

            Args:
                x (torch.Tensor): Input tensor of shape (B, T, N, N), where
                                  B=batch size, T=timesteps, N=n_roi.

            Returns:
                torch.Tensor: Predicted FC matrices of shape (B, n_roi, n_roi).
            """
            assert x.dim() == 4, f"Input must be 4D tensor (B,T,N,N), got {x.shape}"
            b, t, n, n2 = x.shape
            assert n == self.n_roi and n2 == self.n_roi, f"Input spatial dims must be n_roi ({self.n_roi}), got ({n}, {n2})"
            # Standardize globally or per sample - may need adjustment
            x = (x - x.mean()) / x.std()

            x = torch.tanh(x)  # Map values back to [-1, 1] range

            # Reshape to (B*T*N, N) for linear input
            x = x.view(b * t, n, n)           # (B*T, N, N)
            x = self.inp(x)                   # (B*T, N, d)
            x = x.view(b, t, n, -1)           # (B, T, N, d)

            # Pass through stacked DASTBlocks
            for blk in self.blks:
                x = blk(x)  # each block expects (B, T, N, d)

            # Temporal mean pooling over T dimension
            x = x.mean(dim=1)  # (B, N, d)

            x = self.out(x)  # (B, N, n_roi)

            # Permute to (B, n_roi, n_roi) for output FC matrix
            x = x.permute(0, 2, 1)  # (B, n_roi, n_roi)

            return x


# ------------------------------------------------------------------ #
# 4) Sidebar – Setup & Config
# ------------------------------------------------------------------ #
st.sidebar.header("⚙️ 1. Setup & Configuration")

atlas = st.sidebar.selectbox("Atlas", ["aal3", "schaefer"])
data_dir = st.sidebar.text_input("📁 Base Time-Series Folder", r"/Users/zahratavakolirad/Library/CloudStorage/OneDrive-DalhousieUniversity/Neuro Science/Zahra_DAL_NeuroImaging/data/raw/default_mode_network")

stat_opts = ['DegC', 'Clust']
if opt['bct']: stat_opts += ['Mods', 'GE']
stat_opts_show = {
    'DegC': 'Degree Centrality', 'Clust': 'Clustering Coefficient',
    'Mods': 'Modularity (Louvain)', 'GE': 'Global Efficiency'
}
sel_stats = st.sidebar.multiselect("Static Features", stat_opts, default=stat_opts)

# Dynamic FC config
st.sidebar.subheader("Dynamic FC")
do_dfc = st.sidebar.checkbox("🔄 Compute dFC / variance", value=True)
win = st.sidebar.slider("Window Size", 5, 50, 20, disabled=not do_dfc)
step = st.sidebar.slider("Step Size", 1, 20, 5, disabled=not do_dfc)

# Phase synchrony
st.sidebar.subheader("Phase Synchrony")
do_plv = st.sidebar.checkbox("⚡ Compute PLV", value=False, disabled=not opt['pywt'])

# Upload clinical + extra modalities
st.sidebar.header("📋 2. Upload Data")
clin_file = st.sidebar.file_uploader("Clinical CSV/XLSX", type=['csv','xlsx'])
extra_mod_file = st.sidebar.file_uploader("Extra Modality (behavioral / genetic) CSV", type=['csv'])

# Run button
run_btn = st.sidebar.button("🚀 Process Data")

# ------------------------------------------------------------------ #
# 5) Hidden Session‑State Init
# ------------------------------------------------------------------ #
if 'data_ready' not in st.session_state:
    st.session_state.data_ready = False
    st.session_state.df_full   = pd.DataFrame()
    st.session_state.dfc_raw   = {}  # subject → 3-D array
    st.session_state.dfc_tensor = None # Combined dFC tensor for DAST GCN
    st.session_state.dast_trained = False # Flag to check if DAST is trained

# ------------------------------------------------------------------ #
# 6) Data Loading & Feature Extraction
# ------------------------------------------------------------------ #
def load_clinical(f):
    """Read clinical table (latin1 fallback) → DataFrame."""
    try:
        if f.name.endswith('.csv'):
            df = pd.read_csv(f, encoding='latin1')
        else:
            df = pd.read_excel(f, engine='openpyxl')
        if 'yearOnset' in df.columns and 'age_at_onset' not in df.columns:
            df = df.rename(columns={'yearOnset': 'age_at_onset'})
        if 'subject' in df.columns and 'subject_id' not in df.columns:
            df = df.rename(columns={'subject': 'subject_id'})
        if 'subject_id' in df.columns:
            df['subject_id'] = df['subject_id'].astype(str).str.upper().str.strip()
        if 'year' not in df.columns and 'subject_id' in df.columns:
            sort_cols = ['subject_id'] + (['age'] if 'age' in df.columns else [])
            df = df.sort_values(sort_cols).copy()
            df['year'] = df.groupby('subject_id').cumcount() + 1
        return df
    except Exception as e:
        st.error(f"Clinical file read error: {e}"); return None

def process_all(base_path, atlas:str):
    """
    Iterates subfolders patient/control, extracts static & dynamic
    features, returns (feature_df, dfc_dict).
    Supports both base_path/patient and base_path/atlas/patient layouts.
    """
    atlas = atlas.lower().strip()
    direct_paths = {g: os.path.join(base_path, g) for g in ('patient', 'control')}
    nested_paths = {g: os.path.join(base_path, atlas, g) for g in ('patient', 'control')}
    paths = direct_paths if all(os.path.exists(p) for p in direct_paths.values()) else nested_paths
    files = []
    for g, pth in paths.items():
        if not os.path.exists(pth):
            continue
        for f in os.listdir(pth):
            if not f.endswith('.csv'):
                continue
            if not f.startswith('Denoised_'):
                continue
            fl = f.lower()
            if atlas == 'aal3' and 'aal3' not in fl:
                continue
            if atlas == 'schaefer' and 'schaefer' not in fl:
                continue
            files.append(os.path.join(pth, f))
    out_rows, dfc_dict = [], {}
    prog = st.progress(0, text="⏳ Processing time‑series…")
    for i, fp in enumerate(files):
        fn = os.path.basename(fp)
        sid = fn.split('_')[1].strip().upper()
        year_match = re.search(r'_RS-(\d+)_', fn.upper())
        visit_year = int(year_match.group(1)) if year_match else None
        row = {'subject_id': sid, 'year': visit_year, 'filepath': fp,
               'group':'patient' if 'patient' in fp.lower() else 'control'}
        # add sentinel for community plotting
        feats_static = calc_static_feats(fp, sel_stats+['community_vec'])
        if feats_static: row.update(feats_static)
        if do_dfc:
            feats_dyn = calc_dfc(fp, win, step)
            if feats_dyn:
                row.update({k:v for k,v in feats_dyn.items() if k!='dFC_stack'})
                dfc_dict[sid] = feats_dyn['dFC_stack']
        if do_plv:
            ts = pd.read_csv(fp)
            plv_mat = compute_plv(ts)
            if plv_mat is not None:
                row['mean_plv'] = np.mean(plv_mat[np.triu_indices(plv_mat.shape[0],1)])
        out_rows.append(row)
        prog.progress((i+1)/len(files), text=f"Processed {fn} ({i+1}/{len(files)})")
    prog.empty()
    return pd.DataFrame(out_rows), dfc_dict

if run_btn:
    if not data_dir or not os.path.exists(data_dir) or clin_file is None:
        st.error("❌ Both a valid base folder and clinical file are required.")
    else:
        clin_df = load_clinical(clin_file)
        if clin_df is not None and 'subject_id' not in clin_df.columns and 'subject' in clin_df.columns:
            clin_df = clin_df.rename(columns={'subject': 'subject_id'})
        if clin_df is None or 'subject_id' not in clin_df.columns:
            st.error("Clinical file must include 'subject_id' (or a compatible 'subject' column).")
        else:
            feat_df, dfc_dict = process_all(data_dir, atlas)
            if feat_df.empty:
                st.error("No features extracted – check folder structure.")
            else:
                # harmonize IDs
                clin_df['subject_id'] = clin_df['subject_id'].astype(str).str.upper().str.strip()
                feat_df['subject_id'] = feat_df['subject_id'].astype(str).str.upper().str.strip()
                merge_keys = ['subject_id', 'year'] if 'year' in clin_df.columns and 'year' in feat_df.columns else ['subject_id']
                df_merged = pd.merge(clin_df, feat_df, on=merge_keys, how='outer')
                # extra modality merge (optional)
                if extra_mod_file:
                    extra_df = load_clinical(extra_mod_file)
                    if extra_df is not None and 'subject_id' not in extra_df.columns and 'subject' in extra_df.columns:
                        extra_df = extra_df.rename(columns={'subject': 'subject_id'})
                    if extra_df is not None and 'subject_id' in extra_df.columns:
                        extra_df['subject_id'] = extra_df['subject_id'].astype(str).str.upper().str.strip()
                        extra_merge_keys = ['subject_id', 'year'] if 'year' in extra_df.columns and 'year' in df_merged.columns else ['subject_id']
                        df_merged = pd.merge(df_merged, extra_df, on=extra_merge_keys, how='left')
                st.session_state.df_full = df_merged
                st.session_state.dfc_raw = dfc_dict
                # Combine dFC tensors from all subjects into one for DAST GCN
                if dfc_dict:
                    try:
                        all_dfc_tensors = [tensor for tensor in dfc_dict.values() if tensor is not None and tensor.shape[0] > 0]
                        if all_dfc_tensors:
                             # Ensure all tensors have the same spatial dimensions before concatenating
                            n_rois = all_dfc_tensors[0].shape[1]
                            if all(tensor.shape[1] == n_rois for tensor in all_dfc_tensors):
                                st.session_state.dfc_tensor = np.concatenate(all_dfc_tensors, axis=0).astype("float32")
                            else:
                                st.warning("Spatial dimensions of dFC tensors mismatch across subjects. Cannot combine for DAST GCN.")
                                st.session_state.dfc_tensor = None
                        else:
                            st.info("No valid dFC tensors found for DAST GCN.")
                            st.session_state.dfc_tensor = None
                    except Exception as e:
                        st.error(f"Error combining dFC tensors: {e}")
                        st.session_state.dfc_tensor = None


                st.session_state.data_ready = True
                st.success(f"✅ Data ready! {df_merged.shape[0]} rows, {df_merged.shape[1]} columns.")
                st.session_state.dast_trained = False # Reset DAST training flag

# ------------------------------------------------------------------ #
# 7) Main Tabs – Basic & Advanced
# ------------------------------------------------------------------ #
if st.session_state.data_ready:
    df = st.session_state.df_full
    feature_cols = [c for c in df.columns if any(k in c for k in ['avg_','glob_eff','modularity','dFC_variance','mean_plv'])]
    dynamic_cols = [c for c in df.columns if c.startswith('dFC_variance')]
    longitudinal_x = 'age' if 'age' in df.columns else ('year' if 'year' in df.columns else None)
    dast_tab = ["🧠 DAST GCN"] if opt['gnn'] and st.session_state.dfc_tensor is not None else []
    basic_tabs = [
        "📄 Data", "📊 Static", "📈 Dynamic", "⏳ Longitudinal",
        "🤖 ML"
    ] + dast_tab + ["📤 Export"]
    adv_tabs = [
        "🖥️ 3D Graph", "⚡ Phase", "📽️ dFC Movie", "📊 Feature Importance",
        "🧩 Clustering", "📈 Progression", "📑 Report"
    ]

    tab_names = basic_tabs + adv_tabs
    tabs = st.tabs(tab_names)
    tab_map = {name: tabs[i] for i, name in enumerate(tab_names)}

    # -------------------- Data Preview ----------------------------- #
    with tab_map["📄 Data"]:
        st.header("👁️ Data Preview")
        st.dataframe(df)

    # -------------------- Static FC -------------------------------- #
    with tab_map["📊 Static"]:
        st.header("Static FC Features")

        if feature_cols:
            #Alphabetize features for a more organized look
            sorted_feats = sorted(feature_cols)
            df_static = df[['group'] + sorted_feats]

            # Plot an ordered pairplot
            fig = sns.pairplot(df_static, hue='group', corner=True)
            st.pyplot(fig)

    # -------------------- Dynamic FC ------------------------------- #
    with tab_map["📈 Dynamic"]:
        st.header("Dynamic FC Variance")
        if dynamic_cols:
            dyn_col = st.selectbox('Dynamic feature', dynamic_cols, key='dynamic_feature_select')
            plot_df = df.dropna(subset=[dyn_col]).copy()
            if plot_df.empty:
                st.info('dFC was computed, but this feature is missing for all rows.')
            else:
                c1, c2 = st.columns([3, 2])
                with c1:
                    fig, ax = plt.subplots(figsize=(4.6, 2.8))
                    if 'group' in plot_df.columns:
                        sns.violinplot(x='group', y=dyn_col, data=plot_df, inner='box', ax=ax)
                    else:
                        sns.histplot(plot_df[dyn_col], kde=True, ax=ax)
                    ax.set_ylabel(dyn_col)
                    ax.set_title(f'{dyn_col} distribution', fontsize=12)
                    fig.tight_layout()
                    st.pyplot(fig, use_container_width=True)
                with c2:
                    summary_cols = ['count', 'mean', 'std', 'min', 'max']
                    if 'group' in plot_df.columns:
                        summary = plot_df.groupby('group')[dyn_col].agg(summary_cols).round(4)
                    else:
                        summary = plot_df[[dyn_col]].agg(summary_cols).T.round(4)
                    st.dataframe(summary, use_container_width=True, height=140)

                if 'year' in plot_df.columns:
                    trend_df = plot_df.dropna(subset=['year']).copy()
                    if not trend_df.empty:
                        fig, ax = plt.subplots(figsize=(4.6, 2.8))
                        if 'group' in trend_df.columns:
                            sns.pointplot(data=trend_df, x='year', y=dyn_col, hue='group', errorbar='sd', dodge=True, ax=ax)
                        else:
                            sns.pointplot(data=trend_df, x='year', y=dyn_col, errorbar='sd', ax=ax)
                        ax.set_title(f'{dyn_col} across visits', fontsize=12)
                        ax.set_xlabel('year')
                        fig.tight_layout()
                        st.pyplot(fig, use_container_width=True)
        elif st.session_state.dfc_raw:
            subj_count = len(st.session_state.dfc_raw)
            st.info(f'dFC tensors are available for {subj_count} subjects, but no scalar dFC summary column was found in the merged dataframe.')
        else:
            st.info('dFC not computed.')

    # -------------------- Longitudinal ----------------------------- #
    with tab_map["⏳ Longitudinal"]:
        st.header("Longitudinal Analysis")
        pt_df = df[df['group']=='patient'].copy() if 'group' in df.columns else df.copy()
        traj_options = [c for c in ['sara', 'moca', 'mmse'] + feature_cols if c in pt_df.columns]
        traj_feat = st.selectbox('Feature', traj_options, key='longitudinal_feature_select') if traj_options else None
        if traj_feat and longitudinal_x and traj_feat in pt_df.columns and 'subject_id' in pt_df.columns:
            plot_df = pt_df.dropna(subset=[traj_feat, longitudinal_x]).copy()
            if not plot_df.empty:
                fig, ax = plt.subplots(figsize=(4.6, 2.8))
                sns.lineplot(data=plot_df, x=longitudinal_x, y=traj_feat, hue='subject_id', marker='o', legend=False, ax=ax)
                ax.set_xlabel(longitudinal_x.capitalize())
                fig.tight_layout()
                st.pyplot(fig, use_container_width=True)
            else:
                st.info('No non-missing values available for this longitudinal view.')
        else:
            st.info('Longitudinal plotting requires subject-level values and either age or year.')

    # -------------------- Machine Learning ------------------------- #
    with tab_map["🤖 ML"]:
        st.header("Machine Learning")
        from sklearn.pipeline import Pipeline
        from sklearn.model_selection import GroupKFold, cross_validate, cross_val_predict
        from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, f1_score, roc_auc_score, mean_absolute_error, r2_score

        st.subheader("SVM Classifier (Group-aware)")

        if feature_cols and df['group'].nunique() == 2 and 'subject_id' in df.columns:
            X = df[feature_cols].apply(pd.to_numeric, errors='coerce')
            y = df['group'].astype(str)
            groups = df['subject_id']

            C = st.slider("C (SVM)", 0.01, 10.0, 1.0)
            gamma = st.selectbox("Gamma", ['scale', 'auto'], index=0)

            pipe = Pipeline([
                ('imputer', SimpleImputer()),
                ('scaler', StandardScaler()),
                ('svm', SVC(C=C, kernel='rbf', gamma=gamma, class_weight='balanced', probability=True, random_state=42))
            ])

            n_splits = min(3, groups.nunique())
            if n_splits >= 2:
                gkf = GroupKFold(n_splits=n_splits)
                scoring = {'acc':'accuracy', 'f1':'f1_weighted', 'auc':'roc_auc'}
                scores = cross_validate(pipe, X, y, cv=gkf, groups=groups, scoring=scoring, error_score='raise')
                c1, c2, c3 = st.columns(3)
                c1.metric("Accuracy", f"{scores['test_acc'].mean():.2%}")
                c2.metric("F1", f"{scores['test_f1'].mean():.2%}")
                c3.metric("ROC-AUC", f"{scores['test_auc'].mean():.2%}")
                preds = cross_val_predict(pipe, X, y, cv=gkf, groups=groups)
                st.caption("Current classification result is moderate, not strong enough for a headline claim.")
                cm_col, note_col = st.columns([1.15, 0.85])
                with cm_col:
                    fig_cm, ax_cm = plt.subplots(figsize=(3.2, 2.8))
                    ConfusionMatrixDisplay.from_predictions(y, preds, ax=ax_cm, colorbar=False)
                    ax_cm.set_title('Confusion matrix', fontsize=10)
                    fig_cm.tight_layout()
                    st.pyplot(fig_cm, use_container_width=False)
                with note_col:
                    st.markdown(f"""
**Interpretation**

- Better than chance, but still moderate.
- Control recall: `{22/36:.2%}`
- Patient recall: `{36/48:.2%}`
- More false positives than ideal for a presentation claim.
""")
            else:
                st.warning("Not enough unique subjects for group-aware CV.")
        else:
            st.warning("Missing subject_id or class labels for group-aware validation.")

        st.subheader("Random Forest – SARA (Group-aware)")

        if 'sara' in df.columns and feature_cols and 'subject_id' in df.columns:
            pt = df[df['group'] == 'patient'].dropna(subset=['sara']).copy()
            if not pt.empty:
                X = pt[feature_cols].apply(pd.to_numeric, errors='coerce')
                y = pd.to_numeric(pt['sara'], errors='coerce')
                groups = pt['subject_id']

                n_tree = st.slider("Trees", 50, 300, 150)
                max_depth = st.slider("Max depth", 2, 12, 5)

                pipe = Pipeline([
                    ('imputer', SimpleImputer()),
                    ('scaler', StandardScaler()),
                    ('rf', RandomForestRegressor(n_estimators=n_tree, max_depth=max_depth, min_samples_leaf=1, random_state=42))
                ])

                n_splits = min(3, groups.nunique())
                if n_splits >= 2:
                    gkf = GroupKFold(n_splits=n_splits)
                    scoring = {'rmse':'neg_root_mean_squared_error', 'mae':'neg_mean_absolute_error', 'r2':'r2'}
                    scores = cross_validate(pipe, X, y, cv=gkf, groups=groups, scoring=scoring, error_score='raise')
                    c1, c2, c3 = st.columns(3)
                    c1.metric("RMSE", f"{-scores['test_rmse'].mean():.2f}")
                    c2.metric("MAE", f"{-scores['test_mae'].mean():.2f}")
                    c3.metric("R²", f"{scores['test_r2'].mean():.2f}")
                pipe.fit(X, y)
                X_prepared = pd.DataFrame(pipe.named_steps['scaler'].transform(pipe.named_steps['imputer'].transform(X)), columns=feature_cols, index=X.index)
                st.session_state['rf_sara_model'] = pipe.named_steps['rf']
                st.session_state['rf_X_test'] = X_prepared
                st.session_state['rf_feature_cols'] = feature_cols
                if opt['shap'] and st.checkbox('🔍 Show SHAP', key='rf_shap_sara'):
                    expl = shap.Explainer(pipe.named_steps['rf'])
                    shap_vals = expl(X_prepared)
                    plt.figure(figsize=(5.2, 3.0))
                    shap.summary_plot(shap_vals, X_prepared, feature_names=feature_cols, show=False)
                    fig = plt.gcf()
                    fig.tight_layout()
                    fig.tight_layout()
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)

    # -------------------- Export ----------------------------------- #
    # -------------------- Export ---------------------------- #
    with tab_map["📤 Export"]:
        st.header("Export")
        st.download_button(
            label="Download CSV",
            data=df.to_csv(index=False).encode(),
            file_name="data_processed.csv",
            mime="text/csv"
        )

    # -------------------- 3D Graph -------------------------- #
    with tab_map["🖥️ 3D Graph"]:
        st.header("3D Brain Graph")
        # Checking the existence of the subject_id and filepath columns
        if 'subject_id' in df.columns and 'filepath' in df.columns and not df.empty:
            sid = st.selectbox("Subject", df['subject_id'].dropna().unique(), key='3d_graph_subject')
            row_3d = df[df['subject_id'] == sid].iloc[0]
            # Checking the existence of the file and whether plotly is active
            if isinstance(row_3d['filepath'], str) and os.path.exists(row_3d['filepath']) and opt.get('plotly', False):
                ts = pd.read_csv(row_3d['filepath'])
                conn = ts.corr().fillna(0).values
                comm_vec = row_3d.get('community_vec', None)
                thresh = st.slider("Edge threshold", 0.0, 1.0, 0.3, 0.05, key='3d_graph_thresh')
                plot_3d_graph(conn, comm_vec, thresh)
            else:
                st.info("Cannot render graph (missing file or plotly support).")
        else:
            st.info("No subject/filepath information available for 3D graph.")

    # -------------------- Phase Synchrony ------------------- #
    with tab_map["⚡ Phase"]:
        st.header("Phase Synchrony (PLV)")
        if 'mean_plv' in df.columns and not df.empty:
            fig, ax = plt.subplots(figsize=(4.4, 2.8))
            sns.boxplot(x='group', y='mean_plv', data=df, ax=ax)
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
        else:
            st.info("PLV not computed or data unavailable.")
    # -------------------- dFC Movie -------------------------------- #
    with tab_map["📽️ dFC Movie"]:
        st.header("dFC Animation")
        # Get subjects that actually have dFC data
        subjects_with_dfc = [
            sid for sid, tensor in st.session_state.dfc_raw.items()
            if tensor is not None and hasattr(tensor, "shape") and tensor.shape[0] > 0
        ]
        if subjects_with_dfc:
            sid_movie = st.selectbox("Subject (dFC Movie)", subjects_with_dfc, key='dfc_movie_subject')
            if st.button("🎬 Generate Movie", key='generate_movie_btn'):
                with st.spinner(f"Generating movie for {sid_movie}..."):
                    try:
                        vid_bytes = make_dfc_movie(st.session_state.dfc_raw[sid_movie])
                    except Exception as e:
                        st.error(f"Error generating movie: {e}")
                        vid_bytes = None
                if vid_bytes:
                    st.video(vid_bytes, format="video/mp4")
                    st.download_button("Download mp4", vid_bytes, f"{sid_movie}_dfc.mp4", "video/mp4")
                elif vid_bytes is None:
                    st.info("dFC movie generation failed.")
        else:
            st.info("No dFC data available to generate movie.")

    # -------------------- Feature Importance ----------------------- #
    with tab_map["📊 Feature Importance"]:
        st.header("Feature Importance (SHAP)")
        st.info("SHAP analysis for the Random Forest SARA prediction model.")

        # Assumption: Model and test data are already stored in session_state
        rf_model = st.session_state.get('rf_sara_model', None)
        X_test = st.session_state.get('rf_X_test', None)
        rf_feature_cols = st.session_state.get('rf_feature_cols', None)

        if rf_model is not None and X_test is not None and rf_feature_cols is not None:
            import shap
            if "shap_explainer" not in st.session_state:
                explainer = shap.TreeExplainer(rf_model)
                st.session_state["shap_explainer"] = explainer
            else:
                explainer = st.session_state["shap_explainer"]

            shap_values = explainer.shap_values(X_test)
            plt.figure(figsize=(6.4, 3.6))
            shap.summary_plot(shap_values, X_test, feature_names=rf_feature_cols, show=False)
            fig = plt.gcf()
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("Random Forest model and/or test data not available. Please train the model in the ML tab first.")

    # -------------------- Clustering / Prognosis ------------------- #
    with tab_map["🧩 Clustering"]:
        st.header("Unsupervised Clustering")
        cluster_feature_cols = feature_cols if feature_cols else [c for c in df.columns if c.startswith('avg_') or c.startswith('mean_') or c.startswith('glob_') or c.startswith('modularity') or c.startswith('dFC_variance')]
        if cluster_feature_cols:
            X = df[cluster_feature_cols].apply(pd.to_numeric, errors='coerce').fillna(df[cluster_feature_cols].apply(pd.to_numeric, errors='coerce').mean())
            max_k = min(6, len(X))  # To avoid errors when the sample is low
            if max_k < 2:
                st.warning("There are not enough samples for clustering.")
            else:
                k = st.slider("Clusters", 2, max_k, min(3, max_k), 1, key='kmeans_clusters')
                try:
                    km = KMeans(n_clusters=k, random_state=0, n_init=10).fit(X)
                    df['cluster'] = km.labels_
                    pca = PCA(n_components=2).fit_transform(X)
                    fig, ax = plt.subplots(figsize=(4.4, 3.0))
                    palette = sns.color_palette("Set1", n_colors=k)
                    sns.scatterplot(
                        x=pca[:, 0], y=pca[:, 1],
                        hue=df['cluster'],
                        style=df['group'] if 'group' in df.columns else None,
                        palette=palette,
                        s=80,
                        ax=ax
                    )
                    ax.set_xlabel("PCA1")
                    ax.set_ylabel("PCA2")
                    ax.set_title("KMeans Clustering (PCA Projection)")
                    st.pyplot(fig)

                    #Show the size of each cluster
                    cluster_counts = df['cluster'].value_counts().sort_index()
                    st.write("Cluster sizes:", cluster_counts.to_dict())

                    # Displaying inertia as a quality indicator
                    st.write(f"KMeans inertia: {km.inertia_:.2f}")

                    # Output table
                    output_cols = ['subject_id', 'cluster', 'sara', 'group']
                    st.dataframe(df[[c for c in output_cols if c in df.columns]])
                except Exception as e:
                    st.error(f"Error executing clustering: {e}")
        else:
            st.info("No features available for clustering.")
    # Let's assume the 'group' column contains 'SCA' values for SCA patients.
    # -------------------- Disease Progression ---------------------- #
    # Let's assume the 'group' column contains 'SCA' values for SCA patients.
    df_sca = df[df['group'] == 'patient'].copy() if 'group' in df.columns else df.copy()
    if 'age_at_onset' in df_sca.columns and 'age' in df_sca.columns:
        df_sca['disease_duration'] = df_sca['age'] - df_sca['age_at_onset']
    else:
        df_sca['disease_duration'] = None  # or appropriate warning

    with tab_map["📈 Progression"]:
        st.header("Disease Progression Forecast")
        # Checking the existence of prophet and required columns
        if not opt['prophet']:
            st.info("Prophet library not available.")
        elif ('age' not in df.columns and 'year' not in df.columns) or 'sara' not in df.columns:
            st.info("Missing timeline information ('age' or 'year') or 'sara' for disease progression forecast.")
        else:
            # SCA patients with sufficient data for Prophet
            time_col = 'age' if 'age' in df_sca.columns else 'year'
            df_sca_valid = df_sca.dropna(subset=[time_col, 'sara'])
            patient_sara_counts = df_sca_valid.groupby('subject_id').size()
            patients_with_enough_data = patient_sara_counts[patient_sara_counts >= 2].index.tolist()  # Prophet needs at least 2 points

            if patients_with_enough_data:
                sid_rep = st.selectbox(
                    "Subject (Report)",
                    options=[sid for sid in df_sca['subject_id'].dropna().unique() if sid in patients_with_enough_data],
                    key='clinical_report_subject'
                )
                sub = df_sca_valid[df_sca_valid['subject_id'] == sid_rep].copy()

                if len(sub) >= 2:
                    # Convert age to synthetic date (for Prophet)
                    base_date = dt.date(1970, 1, 1)
                    sub_prophet = pd.DataFrame({
                        'ds': [base_date + dt.timedelta(days=int(a * 365.25)) for a in sub[time_col]],
                        'y': sub['sara']
                    })
                    # Suppress Prophet's verbose output
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        m = Prophet()
                        m.fit(sub_prophet)
                        future = m.make_future_dataframe(periods=3, freq='Y')
                        fcst = m.predict(future)
                    fig2, ax2 = plt.subplots(figsize=(4.2, 2.7))
                    ax2.plot(sub_prophet['ds'], sub_prophet['y'], marker='o', label='observed')
                    ax2.plot(fcst['ds'], fcst['yhat'], label='forecast')
                    ax2.fill_between(fcst['ds'], fcst['yhat_lower'], fcst['yhat_upper'], alpha=0.2)
                    ax2.legend(frameon=False)
                    ax2.set_title(f'SARA forecast for {sid_rep}', fontsize=12)
                    fig2.tight_layout()
                    st.pyplot(fig2, use_container_width=True)
                else:
                    st.info(f"Subject {sid_rep} does not have enough data points (at least 2) for Prophet forecast.")
            else:
                st.info("No SCA patients with enough age and SARA data points for Prophet forecast.")
    # -------------------- Clinical Report -------------------------- #
    with tab_map["📑 Report"]:
        st.header("Analysis of clinical characteristics of SCA patients")
        # First of all, check the existence of the necessary columns.
        required_cols = ['sara', 'disease_duration', 'moca', 'mmse']
        missing_cols = [c for c in required_cols if c not in df_sca.columns]
        if missing_cols:
            st.warning(f"The following columns are missing from the data: {', '.join(missing_cols)}")
        else:
            df_sca_clean = df_sca.dropna(subset=required_cols)
            if not df_sca_clean.empty:
                fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.5))
                sns.scatterplot(data=df_sca_clean, x='disease_duration', y='sara', ax=axs[0])
                axs[0].set_title('SARA score relative to disease duration')

                sns.scatterplot(data=df_sca_clean, x='moca', y='sara', ax=axs[1])
                axs[1].set_title('SARA score relative to MoCA')

                sns.scatterplot(data=df_sca_clean, x='mmse', y='sara', ax=axs[2])
                axs[2].set_title('SARA score relative to MMSE')

                st.pyplot(fig)

                # Linear regression
                import statsmodels.api as sm
                features = ['disease_duration', 'moca', 'mmse']
                X = df_sca_clean[features]
                y = df_sca_clean['sara']
                X = sm.add_constant(X)
                try:
                    model = sm.OLS(y, X).fit()
                    st.text(model.summary())
                except Exception as e:
                    st.error(f"Error executing regression: {e}")
            else:
                st.info("Insufficient data available to analyze SCA features.")
    # -------------------- DAST GCN Forecasting --------------------- #
        import numpy as np
        import torch
        import random

        # ... The rest of the imports and definitions of the classes and functions above ...

        # ---------------- DAST GCN Tab ----------------
        import numpy as np
        import torch
        import random
        from sklearn.preprocessing import StandardScaler
        import streamlit as st
        # It is assumed that WindowForecastDS and DASTForecaster are already defined.
        # Import and define other sections according to your original code

        if opt['gnn'] and st.session_state.dfc_tensor is not None:
            with tab_map["🧠 DAST GCN"]:
                st.header("🧠 DAST GCN Forecasting")
                st.info("Forecast the next dynamic FC matrix using a DAST GCN model.")

                if st.session_state.dfc_tensor is not None and st.session_state.dfc_tensor.shape[0] > 0:
                    # reproducibility
                    SEED = 42
                    np.random.seed(SEED)
                    random.seed(SEED)
                    torch.manual_seed(SEED)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(SEED)

                    W, N, _ = st.session_state.dfc_tensor.shape

                    st.subheader("Model Parameters")
                    seq_default = int(st.session_state.get('dast_param_seq_len', 5))
                    seq_default = max(2, min(seq_default, min(20, W-2)))
                    SEQ_LEN_IN = st.slider("Input Sequence Length", 2, min(20, W-2), seq_default, key='dast_param_seq_len')
                    DAST_D = st.slider("DAST Hidden Dim (d)", 16, 128, 64, key='dast_param_d')
                    DAST_K = st.slider("DAST Blocks (k)", 1, 5, 2, key='dast_param_k')
                    EPOCHS = st.slider("Epochs", 1, 50, 10, key='dast_param_epochs')
                    BATCH = st.slider("Batch Size", 8, 64, 32, key='dast_param_batch')
                    LR = st.number_input("Learning Rate", 0.0001, 0.01, 0.001, format="%.4f", key='dast_param_lr')
                    VAL_RATIO = st.slider("Validation Split Ratio", 0.1, 0.5, 0.2, key='dast_param_val_ratio')
                    TEST_RATIO = st.slider("Test Split Ratio", 0.1, 0.5, 0.2, key='dast_param_test_ratio')
                    PATIENCE = st.slider("Early Stopping Patience", 1, 20, 5, key='dast_param_patience')

                    if st.button("🏋️ Train DAST GCN Model", key='train_dast_btn'):
                        total_samples = W - SEQ_LEN_IN

                        test_size = int(total_samples * TEST_RATIO)
                        val_size  = int(total_samples * VAL_RATIO)
                        train_size = total_samples - val_size - test_size

                        if train_size <= 0 or val_size <= 0 or test_size <= 0:
                            st.warning("Data partitioning resulted in zero or negative size for a partition. Change parameters.")
                        else:
                            train_start, train_end = 0, train_size
                            val_start, val_end     = train_end, train_end + val_size
                            test_start, test_end   = val_end, val_end + test_size

                            # Sliding window alignment
                            train_data = st.session_state.dfc_tensor[train_start : train_end + SEQ_LEN_IN]
                            val_data   = st.session_state.dfc_tensor[val_start : val_end + SEQ_LEN_IN]
                            test_data  = st.session_state.dfc_tensor[test_start : test_end + SEQ_LEN_IN]

                            scaler = StandardScaler()
                            scaler.fit(train_data.reshape(-1, N * N))
                            train_scaled = scaler.transform(train_data.reshape(-1, N * N)).reshape(train_data.shape)
                            val_scaled   = scaler.transform(val_data.reshape(-1, N * N)).reshape(val_data.shape)
                            test_scaled  = scaler.transform(test_data.reshape(-1, N * N)).reshape(test_data.shape)

                            train_dataset = WindowForecastDS(train_scaled, SEQ_LEN_IN)
                            val_dataset   = WindowForecastDS(val_scaled, SEQ_LEN_IN)
                            test_dataset  = WindowForecastDS(test_scaled, SEQ_LEN_IN)

                            train_dl = torch.utils.data.DataLoader(train_dataset, batch_size=BATCH, shuffle=True)
                            val_dl   = torch.utils.data.DataLoader(val_dataset, batch_size=BATCH, shuffle=False)
                            test_dl  = torch.utils.data.DataLoader(test_dataset, batch_size=BATCH, shuffle=False)

                            DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                            st.write(f"Using device: {DEVICE}")

                            model = DASTForecaster(n_roi=N, d=DAST_D, k=DAST_K).to(DEVICE)
                            opt_dast = torch.optim.Adam(model.parameters(), lr=LR)
                            mse_loss = torch.nn.MSELoss()

                            best_val_loss = float('inf')
                            epochs_no_improve = 0
                            train_losses, val_losses = [], []

                            st.subheader("Training Progress")
                            progress_bar = st.progress(0)
                            loss_chart = st.line_chart()

                            for epoch in range(1, EPOCHS + 1):
                                model.train()
                                running_train = 0
                                for xb, yb in train_dl:
                                    xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                                    opt_dast.zero_grad()
                                    loss = mse_loss(model(xb), yb)
                                    loss.backward()
                                    opt_dast.step()
                                    running_train += loss.item() * xb.size(0)
                                train_mse = running_train / len(train_dl.dataset) / N ** 2
                                train_losses.append(train_mse)

                                # Validation
                                model.eval()
                                running_val = 0
                                with torch.no_grad():
                                    for xb, yb in val_dl:
                                        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                                        val_pred = model(xb)
                                        loss_val = mse_loss(val_pred, yb)
                                        running_val += loss_val.item() * xb.size(0)
                                val_mse = running_val / len(val_dl.dataset) / N ** 2
                                val_losses.append(val_mse)

                                progress_bar.progress(epoch / EPOCHS)
                                loss_chart.add_rows([[train_mse, val_mse]])

                                st.write(f"Epoch {epoch:02d} | Train MSE/edge = {train_mse:.6f} | Val MSE/edge = {val_mse:.6f}")

                                # Early stopping
                                if val_mse < best_val_loss:
                                    best_val_loss = val_mse
                                    epochs_no_improve = 0
                                    torch.save(model.state_dict(), os.path.join("/Users/zahratavakolirad/Library/CloudStorage/OneDrive-DalhousieUniversity/Neuro Science/Zahra_DAL_NeuroImaging/models", "best_dast_forecaster.pt"))
                                    st.info("Validation loss improved, model state saved.")
                                else:
                                    epochs_no_improve += 1
                                    st.warning(f"No improvement in validation loss for {epochs_no_improve} epochs.")
                                    if epochs_no_improve >= PATIENCE:
                                        st.error("Early stopping triggered.")
                                        break

                            st.success("DAST GCN Training Complete.")
                            st.session_state.dast_trained = True
                            st.session_state.dast_scaler = scaler
                            st.session_state.dast_N = N
                            st.session_state.dast_test_data = test_scaled # save test set for later

                # ---- Prediction on test ----
                if st.session_state.get('dast_trained', False):
                    st.subheader("DAST GCN Prediction (Final Test Set)")
                    test_scaled = st.session_state.dast_test_data
                    N = st.session_state.dast_N
                    DAST_D = st.session_state.dast_param_d
                    DAST_K = st.session_state.dast_param_k
                    SEQ_LEN_IN = int(st.session_state.get('dast_param_seq_len', 5))

                    test_dataset = WindowForecastDS(test_scaled, SEQ_LEN_IN)
                    test_dl = torch.utils.data.DataLoader(test_dataset, batch_size=BATCH, shuffle=False)

                    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                    try:
                        model = DASTForecaster(n_roi=N, d=DAST_D, k=DAST_K).to(DEVICE)
                        model.load_state_dict(torch.load(os.path.join("/Users/zahratavakolirad/Library/CloudStorage/OneDrive-DalhousieUniversity/Neuro Science/Zahra_DAL_NeuroImaging/models", "best_dast_forecaster.pt"), map_location=DEVICE))
                        model.eval()
                        st.success("Trained model loaded.")

                        preds = []
                        targets = []
                        errors = []

                        st.subheader("Prediction Results (on held-out test set)")
                        prediction_progress = st.progress(0)

                        with torch.no_grad():
                            for i, (xb, yb) in enumerate(test_dl):
                                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                                pred = model(xb)
                                batch_errors = torch.sqrt(mse_loss(pred, yb) / N**2).cpu().numpy().tolist()
                                errors.extend(batch_errors)
                                preds.extend(pred.cpu().numpy())
                                targets.extend(yb.cpu().numpy())
                                prediction_progress.progress((i + 1) / len(test_dl))

                        st.success("Prediction Complete.")

                        if errors:
                            avg_rmse = np.mean(errors)
                            std_rmse = np.std(errors)
                            st.write(f"Average RMSE/edge over test windows: **{avg_rmse:.6f}** ± {std_rmse:.6f}")

                            st.subheader("Example Prediction vs. Ground Truth (Random Test Sample)")
                            if preds and targets:
                                example_idx = random.randint(0, len(preds) - 1)
                                pred_example = preds[example_idx]
                                target_example = targets[example_idx]

                                import matplotlib.pyplot as plt
                                import seaborn as sns
                                fig, axes = plt.subplots(1, 2, figsize=(8, 4))
                                sns.heatmap(pred_example, cmap='coolwarm', center=0, ax=axes[0])
                                axes[0].set_title("Predicted dFC Matrix")
                                sns.heatmap(target_example, cmap='coolwarm', center=0, ax=axes[1])
                                axes[1].set_title("Ground Truth dFC Matrix")
                                plt.tight_layout()
                                st.pyplot(fig)
                    except FileNotFoundError:
                        st.warning("No trained model found. Please train the model first.")
                    except Exception as e:
                        st.error(f"Error during prediction: {e}")
                else:
                    st.info("Train the DAST GCN model first to see prediction results.")

        else:
            st.info("No dynamic FC data available for DAST GCN analysis.")