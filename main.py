#%%
import zipfile
import rasterio
import numpy as np
import japanize_matplotlib
import matplotlib.pyplot as plt
from scipy import ndimage
from scipy.interpolate import RegularGridInterpolator
from fgdparser.xmlDem import xmlDem
from fgdparser.DemMerger import DemMerger

# %%
def read_gml_from_zip(zip_path, target_filename=""):
    # zipファイルを開く
    with zipfile.ZipFile(zip_path, 'r') as zf:
        # 中のファイルリストを確認（必要なら）
        return zf.namelist()
def read_bytes_from_zip(zip_path: str, target_filename: str) -> bytes:
    with zipfile.ZipFile(zip_path, 'r') as zf:
        with zf.open(target_filename) as file:
            file_bytes = file.read()  # ← ここでbytesオブジェクトを取得！
            return file_bytes

zip_path = "./data/FG-GML-523971-DEM1A-20250613.zip"
xml_list = read_gml_from_zip(zip_path)
s = [read_bytes_from_zip(zip_path,file) for file in xml_list]
print(len(s))
# %%
dems = []
for i, _ in enumerate(s):
    print(i)
    dem = xmlDem()
    dem.read_xml(_)
    dems += [dem]
# %%
merger = DemMerger(dems)
merger.merge_dems()
merger.save_as_cog("output_cog.tif")

# %%

def calculate_slope(dem_array, cell_size=1.0):
    """
    DEMデータから斜面勾配を計算する
    
    Parameters:
    dem_array: numpy array - DEM標高データ
    cell_size: float - セルサイズ（メートル）
    
    Returns:
    slope_degrees: numpy array - 斜面勾配（度）
    """
    # ソーベルフィルターでx方向とy方向の勾配を計算
    dx = ndimage.sobel(dem_array, axis=1) / (8 * cell_size)
    dy = ndimage.sobel(dem_array, axis=0) / (8 * cell_size)
    
    # 勾配の大きさを計算
    slope_radians = np.arctan(np.sqrt(dx*dx + dy*dy))
    
    # ラジアンを度に変換
    slope_degrees = np.degrees(slope_radians)
    
    return slope_degrees

def save_slope_raster(input_raster_path, output_path, cell_size=None):
    """
    ラスターファイルから斜面勾配を計算して保存する
    
    Parameters:
    input_raster_path: str - 入力DEMファイルのパス
    output_path: str - 出力斜面勾配ラスターのパス
    cell_size: float - セルサイズ（Noneの場合は自動取得）
    """
    with rasterio.open(input_raster_path) as src:
        # DEMデータを読み込み
        dem_data = src.read(1)
        
        # セルサイズを取得（指定されていない場合）
        if cell_size is None:
            cell_size = abs(src.transform[0])  # x方向の解像度
        
        # 斜面勾配を計算
        slope = calculate_slope(dem_data, cell_size)
        
        # メタデータをコピーして更新
        meta = src.meta.copy()
        meta.update(dtype=rasterio.float32, nodata=-9999)
        
        # 斜面勾配ラスターを保存
        with rasterio.open(output_path, 'w', **meta) as dst:
            dst.write(slope.astype(rasterio.float32), 1)
    
    print(f"斜面勾配ラスターを保存しました: {output_path}")

# %%
# 斜面勾配計算の実行例
input_file = "./data/created/extarct.tif"
slope_output = "slope_degrees.tif"

raster = rasterio.open(input_file)
dem = raster.read(1)
# %%

try:
    save_slope_raster(input_file, slope_output)
    print(f"斜面勾配計算が完了しました。出力ファイル: {slope_output}")
    
    # 結果を確認
    with rasterio.open(slope_output) as slope_raster:
        slope_data = slope_raster.read(1)
        print("斜面勾配統計:")
        print(f"  最小値: {np.nanmin(slope_data):.2f}度")
        print(f"  最大値: {np.nanmax(slope_data):.2f}度")
        print(f"  平均値: {np.nanmean(slope_data):.2f}度")
        print(f"  標準偏差: {np.nanstd(slope_data):.2f}度")
        
except FileNotFoundError:
    print(f"入力ファイルが見つかりません: {input_file}")
    print("まずDEMデータの処理を実行してください。")

# %%
# 可視化用コード（オプション）
def visualize_slope(slope_raster_path):
    """斜面勾配ラスターを可視化する"""
    import matplotlib.pyplot as plt
    
    with rasterio.open(slope_raster_path) as src:
        slope_data = src.read(1)
        
        plt.figure(figsize=(12, 8))
        
        # 斜面勾配マップ
        plt.subplot(1, 2, 1)
        im1 = plt.imshow(slope_data, cmap='terrain', vmin=0, vmax=45)
        plt.colorbar(im1, label='斜面勾配 (度)')
        plt.title('斜面勾配マップ')
        plt.axis('off')
        
        # # ヒストグラム
        # plt.subplot(1, 2, 2)
        # valid_slopes = slope_data[~np.isnan(slope_data)]
        # plt.hist(valid_slopes, bins=50, alpha=0.7, edgecolor='black')
        # plt.xlabel('斜面勾配 (度)')
        # plt.ylabel('頻度')
        # plt.title('斜面勾配分布')
        # plt.grid(True, alpha=0.3)
        
        # plt.tight_layout()
        # plt.show()

# 可視化実行（斜面勾配ファイルが存在する場合）
try:
    visualize_slope(slope_output)
except Exception as e:
    print(f"可視化をスキップしました: {e}")
# %%
class calc_yi:
    def __init__(self,
                 thetamax,
                 thetamin,
                 ymax,
                 ymin):
        self.thetamax = thetamax
        self.thetamin = thetamin
        self.ymax = ymax
        self.ymin = ymin
        self.delta = ymin / ymax

    def calc_yi(self,theta):
        return self.ymax * (1- (np.tan(np.deg2rad(theta)) - np.tan(np.deg2rad(self.thetamin)))
             / (np.tan(np.deg2rad(self.thetamax)) - np.tan(np.deg2rad(self.thetamin)))) * (1-self.delta)

# %%
array_yi = calc_yi(thetamax=60,thetamin=0,ymax=2.7,ymin=0.).calc_yi(slope_data)
# %%
plt.figure(figsize=(12, 8))
# 斜面勾配マップ
plt.subplot(1, 2, 1)
im1 = plt.imshow(array_yi, cmap='terrain', vmin=0, vmax=3)
plt.colorbar(im1, label='斜面勾配 (度)')
plt.title('斜面勾配マップ')
#plt.axis('off')
output_path = "./data/created/base_dem.tif"
base_dem = dem - array_yi

# -9999以外の場所にのみマスク処理を適用
valid_mask = dem != -9999  # NoData値以外をTrue
base_dem_masked = np.where(valid_mask, base_dem, -9999)  # 有効な場所のみ計算結果を使用

with rasterio.open(output_path, 'w', **raster.meta) as dst:
    dst.write(base_dem_masked.astype(rasterio.float32), 1)
# %%
dem.min()
# %%
class CrossSectionAnalyzer:
    """断面図分析クラス"""
    
    def __init__(self, dem_path, slope_path=None):
        """
        初期化
        
        Parameters:
        dem_path: str - DEMファイルのパス
        slope_path: str - 斜面勾配ファイルのパス（オプション）
        """
        # DEMデータを読み込み
        self.dem_dataset = rasterio.open(dem_path)
        self.dem_data = self.dem_dataset.read(1)
        self.transform = self.dem_dataset.transform
        self.crs = self.dem_dataset.crs
        
        # 斜面勾配データを読み込み（指定されている場合）
        self.slope_data = None
        if slope_path:
            with rasterio.open(slope_path) as slope_dataset:
                self.slope_data = slope_dataset.read(1)
        
        # 座標グリッドを作成
        height, width = self.dem_data.shape
        self.x_coords = np.arange(width) * self.transform[0] + self.transform[2]
        self.y_coords = np.arange(height) * self.transform[4] + self.transform[5]
        
        # 補間器を作成
        self.dem_interpolator = RegularGridInterpolator(
            (self.y_coords[::-1], self.x_coords), 
            np.flipud(self.dem_data),
            method='linear',
            bounds_error=False,
            fill_value=np.nan
        )
        
        if self.slope_data is not None:
            self.slope_interpolator = RegularGridInterpolator(
                (self.y_coords[::-1], self.x_coords), 
                np.flipud(self.slope_data),
                method='linear',
                bounds_error=False,
                fill_value=np.nan
            )
    
    def define_cross_section_line(self, start_point, end_point, num_points=100):
        """
        断面線を定義する
        
        Parameters:
        start_point: tuple - 開始点の座標 (x, y)
        end_point: tuple - 終了点の座標 (x, y)
        num_points: int - 断面線上のサンプル点数
        
        Returns:
        line_coords: numpy array - 断面線上の座標配列
        """
        x_start, y_start = start_point
        x_end, y_end = end_point
        
        # 断面線上の座標を生成
        x_line = np.linspace(x_start, x_end, num_points)
        y_line = np.linspace(y_start, y_end, num_points)
        
        return np.column_stack([x_line, y_line])
    
    def extract_profile_data(self, line_coords):
        """
        断面線に沿った標高・勾配データを抽出する
        
        Parameters:
        line_coords: numpy array - 断面線上の座標配列
        
        Returns:
        profile_data: dict - 抽出されたプロファイルデータ
        """
        # 距離を計算
        distances = np.zeros(len(line_coords))
        for i in range(1, len(line_coords)):
            dx = line_coords[i, 0] - line_coords[i-1, 0]
            dy = line_coords[i, 1] - line_coords[i-1, 1]
            distances[i] = distances[i-1] + np.sqrt(dx**2 + dy**2)
        
        # 標高を補間
        elevations = self.dem_interpolator(line_coords)
        
        # 斜面勾配を補間（データがある場合）
        slopes = None
        if self.slope_data is not None:
            slopes = self.slope_interpolator(line_coords)
        
        return {
            'distances': distances,
            'coordinates': line_coords,
            'elevations': elevations,
            'slopes': slopes
        }
    
    def plot_cross_section(self, profile_data, title="断面図", figsize=(12, 8)):
        """
        断面図を描画する
        
        Parameters:
        profile_data: dict - プロファイルデータ
        title: str - グラフのタイトル
        figsize: tuple - 図のサイズ
        """
        fig, axes = plt.subplots(2, 1, figsize=figsize, sharex=True)
        
        # 標高プロファイル
        ax1 = axes[0]
        ax1.plot(profile_data['distances'], profile_data['elevations'], 'b-', linewidth=2)
        ax1.set_ylabel('標高 (m)', fontsize=12)
        ax1.set_title(title, fontsize=14)
        ax1.grid(True, alpha=0.3)
        ax1.fill_between(profile_data['distances'], profile_data['elevations'], 
                        alpha=0.3, color='brown')
        
        # 斜面勾配プロファイル（データがある場合）
        ax2 = axes[1]
        if profile_data['slopes'] is not None:
            ax2.plot(profile_data['distances'], profile_data['slopes'], 'r-', linewidth=2)
            ax2.set_ylabel('斜面勾配 (度)', fontsize=12)
            ax2.fill_between(profile_data['distances'], profile_data['slopes'], 
                           alpha=0.3, color='red')
        else:
            ax2.text(0.5, 0.5, '斜面勾配データがありません', 
                    ha='center', va='center', transform=ax2.transAxes)
        
        ax2.set_xlabel('距離 (m)', fontsize=12)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        return fig
    
    def interactive_cross_section(self):
        """
        インタラクティブに断面線を選択して断面図を作成する
        """
        print("地形図をクリックして断面線の開始点と終了点を選択してください...")
        
        # 地形図を表示
        fig, ax = plt.subplots(figsize=(10, 8))
        im = ax.imshow(self.dem_data, extent=[
            self.x_coords[0], self.x_coords[-1],
            self.y_coords[-1], self.y_coords[0]
        ], cmap='terrain', aspect='equal')
        plt.colorbar(im, label='標高 (m)')
        ax.set_title('断面線を選択してください（2点をクリック）')
        ax.set_xlabel('X座標')
        ax.set_ylabel('Y座標')
        
        # クリック点を保存するリスト
        clicked_points = []
        
        def on_click(event):
            if event.inaxes != ax:
                return
            
            x, y = event.xdata, event.ydata
            clicked_points.append((x, y))
            
            # 点をプロット
            ax.plot(x, y, 'ro', markersize=8)
            
            if len(clicked_points) == 1:
                ax.set_title('終了点をクリックしてください')
            elif len(clicked_points) == 2:
                # 線を描画
                xs = [clicked_points[0][0], clicked_points[1][0]]
                ys = [clicked_points[0][1], clicked_points[1][1]]
                ax.plot(xs, ys, 'r-', linewidth=2)
                ax.set_title('断面線が設定されました')
                
                # 断面図を作成
                line_coords = self.define_cross_section_line(
                    clicked_points[0], clicked_points[1]
                )
                profile_data = self.extract_profile_data(line_coords)
                self.plot_cross_section(profile_data, 
                    f"断面図: ({clicked_points[0][0]:.0f}, {clicked_points[0][1]:.0f}) - ({clicked_points[1][0]:.0f}, {clicked_points[1][1]:.0f})")
                
            plt.draw()
        
        # クリックイベントを接続
        fig.canvas.mpl_connect('button_press_event', on_click)
        plt.show()

def create_predefined_cross_sections(dem_path, slope_path=None):
    """
    事前定義された断面線で断面図を作成する例
    
    Parameters:
    dem_path: str - DEMファイルのパス
    slope_path: str - 斜面勾配ファイルのパス
    """
    analyzer = CrossSectionAnalyzer(dem_path, slope_path)
    
    # DEMの範囲を取得
    with rasterio.open(dem_path) as src:
        bounds = src.bounds
        width = bounds.right - bounds.left
        height = bounds.top - bounds.bottom
    
    # 事前定義された断面線の例
    cross_sections = [
        {
            'name': '東西断面（中央）',
            'start': (bounds.left + width * 0.1, bounds.bottom + height * 0.5),
            'end': (bounds.right - width * 0.1, bounds.bottom + height * 0.5)
        },
        {
            'name': '南北断面（中央）',
            'start': (bounds.left + width * 0.5, bounds.bottom + height * 0.1),
            'end': (bounds.left + width * 0.5, bounds.top - height * 0.1)
        },
        {
            'name': '対角線断面',
            'start': (bounds.left + width * 0.1, bounds.bottom + height * 0.1),
            'end': (bounds.right - width * 0.1, bounds.top - height * 0.1)
        }
    ]
    
    # 各断面図を作成
    for section in cross_sections:
        print(f"\n{section['name']}を作成中...")
        line_coords = analyzer.define_cross_section_line(
            section['start'], section['end']
        )
        profile_data = analyzer.extract_profile_data(line_coords)
        analyzer.plot_cross_section(profile_data, section['name'])

# %%
# 断面図作成の実行例
try:
    # DEMファイルと斜面勾配ファイルのパス
    dem_file = "./data/created/extarct.tif"
    slope_file = "slope_degrees.tif"
    
    print("=== 断面図分析を開始します ===")
    
    # 1. 事前定義された断面線で断面図を作成
    print("\n1. 事前定義された断面線で断面図を作成...")
    create_predefined_cross_sections(dem_file, slope_file)
    
    # 2. CrossSectionAnalyzerクラスの使用例
    print("\n2. カスタム断面線の例...")
    analyzer = CrossSectionAnalyzer(dem_file, slope_file)
    
    # DEMの範囲を取得
    with rasterio.open(dem_file) as src:
        bounds = src.bounds
        print(f"DEM範囲: {bounds}")
    
    # カスタム断面線を定義
    custom_start = (bounds.left + (bounds.right - bounds.left) * 0.2, 
                   bounds.bottom + (bounds.top - bounds.bottom) * 0.3)
    custom_end = (bounds.left + (bounds.right - bounds.left) * 0.8, 
                 bounds.bottom + (bounds.top - bounds.bottom) * 0.7)
    
    print(f"カスタム断面線: {custom_start} → {custom_end}")
    
    # 断面線を定義してデータを抽出
    line_coords = analyzer.define_cross_section_line(custom_start, custom_end)
    profile_data = analyzer.extract_profile_data(line_coords)
    
    # 断面図を描画
    analyzer.plot_cross_section(profile_data, "カスタム断面図")
    
    # 3. インタラクティブ断面図の説明
    print("\n3. インタラクティブ断面図を使用する場合:")
    print("   analyzer.interactive_cross_section()")
    print("   ↑このコマンドで地形図上をクリックして断面線を選択できます")
    
    print("\n=== 断面図分析が完了しました ===")
    
except FileNotFoundError as e:
    print(f"ファイルが見つかりません: {e}")
    print("まず以下のファイルが存在することを確認してください:")
    print(f"- DEM: {dem_file}")
    print(f"- 斜面勾配: {slope_file}")
except Exception as e:
    print(f"エラーが発生しました: {e}")

# %%