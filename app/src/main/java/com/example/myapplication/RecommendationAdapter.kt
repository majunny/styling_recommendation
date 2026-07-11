package com.example.myapplication

import android.graphics.Bitmap
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.ImageView
import android.widget.TextView
import androidx.recyclerview.widget.RecyclerView

data class RecommendationItem(
    val itemId: String,
    val score: Float,
    val rawCos: Float,
    val imageBitmap: Bitmap? // 이미지 비트맵 추가
)

class RecommendationAdapter(private val items: List<RecommendationItem>) :
    RecyclerView.Adapter<RecommendationAdapter.ViewHolder>() {

    class ViewHolder(view: View) : RecyclerView.ViewHolder(view) {
        val imageView: ImageView = view.findViewById(R.id.recommendationItemImageView)
        val textView: TextView = view.findViewById(R.id.recommendationItemTextView)
    }

    override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): ViewHolder {
        val view = LayoutInflater.from(parent.context)
            .inflate(R.layout.item_recommendation, parent, false)
        return ViewHolder(view)
    }

    override fun onBindViewHolder(holder: ViewHolder, position: Int) {
        val item = items[position]
        holder.textView.text = "ID: ${item.itemId}\nScore: %.4f\nRaw Cos: %.4f".format(item.score, item.rawCos)
        item.imageBitmap?.let {
            holder.imageView.setImageBitmap(it)
        } ?: holder.imageView.setImageResource(android.R.drawable.ic_menu_gallery) // 기본 이미지
    }

    override fun getItemCount() = items.size
}
