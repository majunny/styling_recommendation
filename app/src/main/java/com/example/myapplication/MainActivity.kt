package com.example.myapplication

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.MediaStore
import android.util.Log
import android.widget.Button
import android.widget.ImageView
import android.widget.TextView
import android.widget.Toast
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import org.json.JSONObject
import org.pytorch.IValue
import org.pytorch.Module
import org.pytorch.Tensor
import org.pytorch.torchvision.TensorImageUtils
import java.io.BufferedReader
import java.io.File
import java.io.FileOutputStream
import java.io.InputStreamReader
import java.nio.FloatBuffer
import java.util.Collections
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.pow
import kotlin.math.sqrt

class MainActivity : AppCompatActivity() {

    private lateinit var selectImageButton: Button
    private lateinit var selectedImageView: ImageView
    private lateinit var recommendationRecyclerView: RecyclerView

    private var cnnModule: Module? = null
    // private var gnnCnnDbModule: Module? = null // GNN+CNN DB는 pt 파일이므로 Module로 로드
    private lateinit var itemIds: List<String>
    private lateinit var zCnn: Array<FloatArray>
    private lateinit var zGnn: Array<FloatArray>
    private lateinit var gDb: Array<FloatArray> // 미리 계산된 DB GNN 임베딩
    private var T: Float = 0.0f
    private var mass: Float = 0.0f
    private var maxK: Int = 0
    private var a: Float = 0.0f
    private var b: Float = 0.0f

    private val excludedItemIds = setOf("3100575", "3003058","3105206","2994357","2296172") // 예시 ID, 사용자가 제외하고 싶은 ID로 변경

    private val pickImage = registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { result ->
        if (result.resultCode == RESULT_OK) {
            val imageUri: Uri? = result.data?.data
            imageUri?.let {
                selectedImageView.setImageURI(it)
                // 이미지 처리 및 추천 로직 시작
                processImageAndRecommend(it)
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContentView(R.layout.activity_main)
        ViewCompat.setOnApplyWindowInsetsListener(findViewById(R.id.main)) { v, insets ->
            val systemBars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            v.setPadding(systemBars.left, systemBars.top, systemBars.right, systemBars.bottom)
            insets
        }

        selectImageButton = findViewById(R.id.selectImageButton)
        selectedImageView = findViewById(R.id.selectedImageView)
        recommendationRecyclerView = findViewById(R.id.recommendationRecyclerView)
        recommendationRecyclerView.layoutManager = LinearLayoutManager(this)

        selectImageButton.setOnClickListener {
            checkPermissionsAndPickImage()
        }

        // 권한 요청
        val permission = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            Manifest.permission.READ_MEDIA_IMAGES
        } else {
            Manifest.permission.READ_EXTERNAL_STORAGE
        }

        if (ContextCompat.checkSelfPermission(this, permission)
            != PackageManager.PERMISSION_GRANTED) {
            ActivityCompat.requestPermissions(this,
                arrayOf(permission),
                REQUEST_CODE_PERMISSIONS)
        } else {
            Thread { loadModelsAndData() }.start()
        }
    }

    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<out String>,
        grantResults: IntArray
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == REQUEST_CODE_PERMISSIONS) {
            if (grantResults.isNotEmpty() && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
                Thread { loadModelsAndData() }.start()
            } else {
                Toast.makeText(this, "권한이 거부되어 이미지를 선택할 수 없습니다.", Toast.LENGTH_SHORT).show()
            }
        }
    }

    private fun checkPermissionsAndPickImage() {
        val permission = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            Manifest.permission.READ_MEDIA_IMAGES
        } else {
            Manifest.permission.READ_EXTERNAL_STORAGE
        }

        if (ContextCompat.checkSelfPermission(this, permission)
            == PackageManager.PERMISSION_GRANTED) {
            openImageChooser()
        } else {
            ActivityCompat.requestPermissions(this,
                arrayOf(permission),
                REQUEST_CODE_PERMISSIONS)
        }
    }

    private fun openImageChooser() {
        val intent = Intent(Intent.ACTION_PICK, MediaStore.Images.Media.EXTERNAL_CONTENT_URI)
        pickImage.launch(intent)
    }

    private fun loadModelsAndData() {
        try {
            // CNN 모델 로드
            cnnModule = Module.load(assetFilePath("my_fashion_resnet_3.0.pt"))
            Log.d(TAG, "CNN model loaded successfully.")

            // gnn_data.json 로드 및 파싱
            val gnnDataJson = loadJsonFromAsset("gnn_data.json")

            // item_ids 로드
            val jsonItemIds = gnnDataJson.getJSONArray("item_ids")
            itemIds = (0 until jsonItemIds.length()).map { jsonItemIds.getString(it) }
            Log.d(TAG, "Item IDs loaded. Count: ${itemIds.size}")

            // Z_cnn 로드
            val jsonZCnn = gnnDataJson.getJSONArray("z_cnn")
            zCnn = Array(jsonZCnn.length()) { i ->
                val row = jsonZCnn.getJSONArray(i)
                FloatArray(row.length()) { j -> row.getDouble(j).toFloat() }
            }
            Log.d(TAG, "Z_cnn loaded. Shape: ${zCnn.size}x${zCnn[0].size}")

            // Z_gnn 로드
            val jsonZGnn = gnnDataJson.getJSONArray("z_gnn")
            zGnn = Array(jsonZGnn.length()) { i ->
                val row = jsonZGnn.getJSONArray(i)
                FloatArray(row.length()) { j -> row.getDouble(j).toFloat() }
            }
            Log.d(TAG, "Z_gnn loaded. Shape: ${zGnn.size}x${zGnn[0].size}")

            // calibration.json 로드
            val calibrationJson = loadJsonFromAsset("calibration.json")
            T = (calibrationJson.optDouble("T", 0.05) ?: 0.05).toFloat()
            mass = (calibrationJson.optDouble("mass", 0.8) ?: 0.8).toFloat()
            maxK = (calibrationJson.optInt("max_k", 50) ?: 50)
            a = (calibrationJson.optDouble("a", 0.0) ?: 0.0).toFloat()
            b = (calibrationJson.optDouble("b", 0.0) ?: 0.0).toFloat()
            Log.d(TAG, "Calibration loaded: T=$T, mass=$mass, maxK=$maxK, a=$a, b=$b")

            // DB 아이템들의 GNN 임베딩을 미리 계산하여 캐싱 (성능 향상)
            Log.d(TAG, "Pre-calculating GNN embeddings for DB items...")
            gDb = Array(zGnn.size) { FloatArray(zGnn[0].size) }
            for (i in zGnn.indices) {
                val (projectedGnn, _) = projectToGnnAuto(zCnn[i], zCnn, zGnn, maxK, T, mass)
                gDb[i] = projectedGnn
            }
            Log.d(TAG, "GNN embeddings for DB items pre-calculated.")

            runOnUiThread {
                Toast.makeText(this, "모델 및 데이터 로드 완료", Toast.LENGTH_SHORT).show()
            }
        } catch (t: Throwable) {
            Log.e(TAG, "Error loading models or data: ${t.message}", t)
            runOnUiThread {
                Toast.makeText(this, "모델 및 데이터 로드 실패: ${t.message}", Toast.LENGTH_LONG).show()
            }
        }
    }

    private fun assetFilePath(assetName: String): String {
        val file = File(filesDir, assetName)
        if (file.exists() && file.length() > 0) {
            return file.absolutePath
        }
        assets.open(assetName).use { `is` ->
            FileOutputStream(file).use { os ->
                val buffer = ByteArray(4 * 1024)
                var read: Int
                while (`is`.read(buffer).also { read = it } != -1) {
                    os.write(buffer, 0, read)
                }
                os.flush()
            }
            return file.absolutePath
        }
    }

    private fun loadJsonFromAsset(fileName: String): JSONObject {
        val jsonString: String
        try {
            val inputStream = assets.open(fileName)
            val size = inputStream.available()
            val buffer = ByteArray(size)
            inputStream.read(buffer)
            inputStream.close()
            jsonString = String(buffer, Charsets.UTF_8)
        } catch (e: Exception) {
            Log.e(TAG, "Error reading JSON from asset: $fileName", e)
            return JSONObject()
        }
        return JSONObject(jsonString)
    }

    private fun sigmoid(x: Float): Float {
        return (1.0 / (1.0 + exp(-x.toDouble()))).toFloat()
    }

    // -----------------------------
    // Utils (Kotlin 변환)
    // -----------------------------
    private fun softmax(x: FloatArray, T: Float): FloatArray {
        val xScaled = x.map { it / max(T, 1e-8f) }.toFloatArray()
        val xMax = xScaled.maxOrNull() ?: 0f
        val ex = xScaled.map { exp(it - xMax) }.toFloatArray()
        val sumEx = ex.sum()
        return ex.map { it / (sumEx + 1e-12f) }.toFloatArray()
    }

    private fun l2normRows(X: Array<FloatArray>): Array<FloatArray> {
        return X.map { row ->
            val norm = sqrt(row.sumOf { it.pow(2).toDouble() }).toFloat()
            row.map { it / (norm + 1e-12f) }.toFloatArray()
        }.toTypedArray()
    }

    private fun l2normVec(x: FloatArray): FloatArray {
        val norm = sqrt(x.sumOf { it.pow(2).toDouble() }).toFloat()
        return x.map { it / (norm + 1e-12f) }.toFloatArray()
    }

    private fun projectToGnnAuto(eCnn: FloatArray, ZCnn: Array<FloatArray>, ZGnn: Array<FloatArray>, maxK: Int, T: Float, mass: Float): Pair<FloatArray, Int> {
        // eCnn: (128,) normalized
        // ZCnn: (N,128) normalized
        // ZGnn: (N,128) normalized
        // returns: g (128,) normalized, used_k (int)

        val sims = FloatArray(ZCnn.size) { i ->
            ZCnn[i].zip(eCnn) { a, b -> a * b }.sum()
        }

        val sortedIndices = sims.indices.sortedByDescending { sims[it] }
        val idxAll = sortedIndices.take(maxK).toIntArray()
        val wAll = softmax(idxAll.map { sims[it] }.toFloatArray(), T)

        var cumulativeSum = 0f
        var usedK = 0
        for (i in wAll.indices) {
            cumulativeSum += wAll[i]
            if (cumulativeSum >= mass) {
                usedK = i + 1
                break
            }
        }
        if (usedK == 0 && wAll.isNotEmpty()) usedK = wAll.size // mass가 너무 커서 break 안 걸리면 전부 사용

        val idx = idxAll.take(usedK).toIntArray()
        val w = wAll.take(usedK).toFloatArray()

        val sumW = w.sum()
        val normalizedW = w.map { it / (sumW + 1e-12f) }.toFloatArray()

        val g = FloatArray(eCnn.size) { 0f }
        for (i in idx.indices) {
            val gnnVec = ZGnn[idx[i]]
            val weight = normalizedW[i]
            for (j in g.indices) {
                g[j] += gnnVec[j] * weight
            }
        }

        return Pair(l2normVec(g), usedK)
    }

    private fun processImageAndRecommend(imageUri: Uri) {
        if (cnnModule == null || itemIds.isEmpty() || zCnn.isEmpty() || zGnn.isEmpty() || !::gDb.isInitialized) {
            Toast.makeText(this, "모델 또는 데이터가 로드되지 않았습니다.", Toast.LENGTH_SHORT).show()
            return
        }

        // recommendationTextView.text = "추천을 생성 중입니다..." // 이 줄 제거

        Thread {
            try {
                val bitmap = MediaStore.Images.Media.getBitmap(contentResolver, imageUri)

                // 이미지 전처리 및 CNN 임베딩 생성
                val inputTensor = TensorImageUtils.bitmapToFloat32Tensor(
                    bitmap,
                    TensorImageUtils.TORCHVISION_NORM_MEAN_RGB,
                    TensorImageUtils.TORCHVISION_NORM_STD_RGB
                )

                val outputTensor = cnnModule!!.forward(IValue.from(inputTensor)).toTensor()
                val eNew = outputTensor.dataAsFloatArray
                val eNewNormalized = l2normVec(eNew)

                // 가상 GNN 임베딩 생성
                val (gNew, kNew) = projectToGnnAuto(eNewNormalized, zCnn, zGnn, maxK, T, mass)
                Log.d(TAG, "New image autoK=$kNew")

                // DB 아이템들도 '동일 방식'으로 투영 (일관성) -> 미리 계산된 gDb 사용
                // val gDb = Array(zGnn.size) { FloatArray(zGnn[0].size) }
                // for (i in zGnn.indices) {
                //     val (projectedGnn, _) = projectToGnnAuto(zCnn[i], zCnn, zGnn, maxK, T, mass)
                //     gDb[i] = projectedGnn
                // }

                // 점수 계산: raw_cos = cos(g_new, g_db[i]) -> calibrated score
                val rawScores = FloatArray(gDb.size) { i ->
                    gDb[i].zip(gNew) { a, b -> a * b }.sum()
                }

                val scores = rawScores.map { raw -> sigmoid(a * raw + b) }.toFloatArray()

                // 결과 정렬 및 필터링
                val recommendations = mutableListOf<Triple<Int, Float, Float>>() // index, score, raw_cos
                for (i in scores.indices) {
                    val itemId = itemIds[i] // 현재 아이템의 ID를 가져옴
                    if (itemId !in excludedItemIds) { // 제외할 ID 목록에 없으면 추가
                        recommendations.add(Triple(i, scores[i], rawScores[i]))
                    }
                }

                recommendations.sortByDescending { it.second } // score 기준으로 내림차순 정렬

                val recommendationItems = mutableListOf<RecommendationItem>()
                var rank = 0
                for (rec in recommendations) {
                    val itemIndex = rec.first
                    val score = rec.second
                    val rawCos = rec.third
                    val itemId = itemIds[itemIndex]

                    // 이미지 로드
                    val imagePath = "images/${itemId}.jpg"
                    val imageBitmap: Bitmap? = try {
                        assets.open(imagePath).use { BitmapFactory.decodeStream(it) }
                    } catch (e: Exception) {
                        Log.e(TAG, "Error loading image $imagePath: ${e.message}")
                        null
                    }

                    recommendationItems.add(RecommendationItem(itemId, score, rawCos, imageBitmap))

                    rank += 1
                    if (rank >= 10) { // topk는 일단 10으로 고정
                        break
                    }
                }

                runOnUiThread {
                    recommendationRecyclerView.adapter = RecommendationAdapter(recommendationItems)
                }

            } catch (e: Exception) {
                Log.e(TAG, "Error processing image and recommending: ${e.message}", e)
                runOnUiThread {
                    // recommendationTextView.text = "추천 중 오류 발생: ${e.message}" // 이 참조도 제거
                    Toast.makeText(this, "추천 중 오류 발생: ${e.message}", Toast.LENGTH_LONG).show()
                }
            }
        }.start()
    }

    companion object {
        private const val REQUEST_CODE_PERMISSIONS = 101
        private const val TAG = "MainActivity"
    }
}
