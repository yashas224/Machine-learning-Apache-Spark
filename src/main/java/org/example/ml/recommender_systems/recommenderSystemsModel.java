package org.example.ml.recommender_systems;

import org.apache.log4j.Level;
import org.apache.log4j.Logger;
import org.apache.spark.ml.recommendation.ALS;
import org.apache.spark.ml.recommendation.ALSModel;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.SparkSession;

import java.util.List;

import static org.apache.spark.sql.functions.col;

public class recommenderSystemsModel {
  public static void main(String[] args) {

    Logger.getLogger("org.apache").setLevel(Level.WARN);
    SparkSession spark = SparkSession
       .builder()
       .appName("Java Spark ML basic-GymCompetitors")
       .master("local[*]")
       .getOrCreate();

    Dataset<Row> ds = spark.read().option("header", true).option("inferSchema", "true")
       .csv("src/main/resources/courseViews.csv");
    ds = ds.withColumn("proportionWatched", col("proportionWatched").multiply(100));
//    ds.show();
//    ds.groupBy("userId").pivot("courseId").sum("proportionWatched").show();

    ALS als = new ALS().setMaxIter(10).setRegParam(0.1)
       .setUserCol("userId")
       .setItemCol("courseId")
       .setRatingCol("proportionWatched");

    ALSModel model = als.fit(ds);
    Dataset<Row> userRecomendation = model.recommendForAllUsers(5);
    userRecomendation.show();
    List<Row> list = userRecomendation.takeAsList(5);
    for(Row r : list) {
      int userID = r.getAs(0);
      String recs = r.getAs(1).toString();
      System.out.println("USer : " + userID + " Recommendations: " + recs);
      ds.filter(row -> row.getAs(0).equals(userID)).show();
    }
  }
}
